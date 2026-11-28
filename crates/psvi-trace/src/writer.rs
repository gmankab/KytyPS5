//! Writing a trace, and extending one with more pages later (`add-pages`).

use crate::format::*;
use crate::reader::{EventRecord, FileInfo, Header, Trace};
use crate::{Error, Result};
use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// Counts of a finished trace.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WriteStats {
    pub events: u64,
    pub pages: u64,
    pub zero_pages: u64,
    pub deltas: u64,
    pub bytes: u64,
}

/// A section record to write.
#[derive(Clone, Debug)]
pub struct SectionInput {
    pub kind: u32,
    pub flags: u32,
    pub frame: u32,
    pub a: u64,
    pub payload: Vec<u8>,
}

impl SectionInput {
    /// An RGBA8 image record (`golden`).
    pub fn image(frame: u32, width: u32, height: u32, rgba8: &[u8]) -> Self {
        let mut p = Vec::with_capacity(IMAGE_SUBHEADER + rgba8.len());
        for v in [width, height, width * 4, IMAGE_FORMAT_RGBA8] {
            p.extend_from_slice(&v.to_le_bytes());
        }
        p.extend_from_slice(rgba8);
        Self {
            kind: section_kind::IMAGE,
            flags: 0,
            frame,
            a: 0,
            payload: p,
        }
    }
}

struct DataFile {
    path: PathBuf,
    out: BufWriter<File>,
    len: u64,
}

impl DataFile {
    fn create(path: PathBuf) -> Result<Self> {
        let f = File::create(&path).map_err(|e| Error::io(&path, e))?;
        Ok(Self {
            out: BufWriter::with_capacity(1 << 20, f),
            path,
            len: 0,
        })
    }

    fn append(path: PathBuf, expect_len: u64) -> Result<Self> {
        let f = OpenOptions::new()
            .append(true)
            .open(&path)
            .map_err(|e| Error::io(&path, e))?;
        let len = f.metadata().map_err(|e| Error::io(&path, e))?.len();
        if len != expect_len {
            return Err(Error::Format(format!(
                "{}: length {len}, header says {expect_len}",
                path.display()
            )));
        }
        Ok(Self {
            out: BufWriter::with_capacity(1 << 20, f),
            path,
            len,
        })
    }

    /// Appends one page at a page-aligned offset; returns the offset.
    fn put_page(&mut self, data: &[u8]) -> Result<u64> {
        debug_assert_eq!(self.len % PAGE_BYTES, 0);
        let off = self.len;
        self.out
            .write_all(data)
            .map_err(|e| Error::io(&self.path, e))?;
        self.len += data.len() as u64;
        Ok(off)
    }

    fn finish(mut self) -> Result<u64> {
        self.out.flush().map_err(|e| Error::io(&self.path, e))?;
        self.out
            .get_ref()
            .sync_data()
            .map_err(|e| Error::io(&self.path, e))?;
        Ok(self.len)
    }
}

/// Builds a trace directory. Pages and deltas may be added in any order; indices are sorted
/// at [`TraceWriter::finish`], which writes `trace.hdr` last (atomically by rename).
pub struct TraceWriter {
    dir: PathBuf,
    flags: u32,
    source_kind: u32,
    pages: DataFile,
    deltas: DataFile,
    page_entries: Vec<PageEntry>,
    page_set: HashSet<u64>,
    delta_entries: Vec<DeltaEntry>,
    events: Vec<EventRecord>,
    frames: Vec<FrameEntry>,
    notes: String,
    golden: Vec<SectionInput>,
    gpu_state: Vec<SectionInput>,
    /// Existing section files kept as they are (append mode).
    kept_files: Vec<FileInfo>,
    zero_pages: u64,
}

impl TraceWriter {
    /// Starts a new trace in `dir`, which must not exist or be empty.
    pub fn create(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        if dir.exists() {
            let mut it = std::fs::read_dir(&dir).map_err(|e| Error::io(&dir, e))?;
            if it.next().is_some() {
                return Err(Error::Exists(dir));
            }
        }
        std::fs::create_dir_all(&dir).map_err(|e| Error::io(&dir, e))?;
        Ok(Self {
            pages: DataFile::create(dir.join(PAGES_FILE))?,
            deltas: DataFile::create(dir.join(DELTAS_FILE))?,
            dir,
            flags: 0,
            source_kind: 0,
            page_entries: Vec::new(),
            page_set: HashSet::new(),
            delta_entries: Vec::new(),
            events: Vec::new(),
            frames: Vec::new(),
            notes: String::new(),
            golden: Vec::new(),
            gpu_state: Vec::new(),
            kept_files: Vec::new(),
            zero_pages: 0,
        })
    }

    /// Reopens a finished trace to add pages and deltas (events and frames stay as they are).
    pub fn append(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let t = Trace::open(&dir)?;
        let h = t.header().clone();
        let size = |n: &str| h.file(n).map_or(0, |f| f.size);
        let page_entries: Vec<PageEntry> =
            (0..t.num_pages()).filter_map(|i| t.page_entry(i)).collect();
        let delta_entries: Vec<DeltaEntry> = (0..t.num_deltas())
            .filter_map(|i| t.delta_entry(i))
            .collect();
        let events = t.events().map(|e| e.to_record()).collect();
        let kept_files = h
            .files
            .iter()
            .filter(|f| f.name == GOLDEN_FILE || f.name == GPU_STATE_FILE)
            .cloned()
            .collect();
        let zero_pages = page_entries
            .iter()
            .filter(|e| e.data_off == ZERO_PAGE)
            .count() as u64;
        drop(t);
        Ok(Self {
            pages: DataFile::append(dir.join(PAGES_FILE), size(PAGES_FILE))?,
            deltas: DataFile::append(dir.join(DELTAS_FILE), size(DELTAS_FILE))?,
            dir,
            flags: h.flags | header_flags::PAGES_EXTENDED,
            source_kind: h.source_kind,
            page_set: page_entries.iter().map(|e| e.addr).collect(),
            page_entries,
            delta_entries,
            events,
            frames: h.frames,
            notes: h.notes,
            golden: Vec::new(),
            gpu_state: Vec::new(),
            kept_files,
            zero_pages,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn set_flags(&mut self, flags: u32) {
        self.flags = flags;
    }

    pub fn set_source_kind(&mut self, kind: u32) {
        self.source_kind = kind;
    }

    pub fn set_notes(&mut self, notes: impl Into<String>) {
        self.notes = notes.into();
    }

    /// Addresses of the pages added so far (unsorted).
    pub fn page_addrs(&self) -> Vec<u64> {
        self.page_entries.iter().map(|e| e.addr).collect()
    }

    pub fn has_page(&self, addr: u64) -> bool {
        self.page_set.contains(&addr)
    }

    /// Adds a baseline page (`data` = 4096 bytes; all-zero pages store no data). Adding a page
    /// twice is an error.
    pub fn add_page(&mut self, addr: u64, data: &[u8]) -> Result<()> {
        if addr % PAGE_BYTES != 0 || data.len() as u64 != PAGE_BYTES {
            return Err(Error::Format(format!(
                "page {addr:#x}: not a whole aligned page"
            )));
        }
        if !self.page_set.insert(addr) {
            return Err(Error::Format(format!("page {addr:#x} added twice")));
        }
        let entry = if data.iter().all(|&b| b == 0) {
            self.zero_pages += 1;
            PageEntry {
                addr,
                data_off: ZERO_PAGE,
                hash: 0,
                delta_first: 0,
                delta_count: 0,
            }
        } else {
            let off = self.pages.put_page(data)?;
            PageEntry {
                addr,
                data_off: off,
                hash: hash(data),
                delta_first: 0,
                delta_count: 0,
            }
        };
        self.page_entries.push(entry);
        Ok(())
    }

    /// The page holds `data` from event `seq` on. The page must be added (before `finish`).
    /// For the same (page, seq) the delta added last wins.
    pub fn add_delta(&mut self, page: u64, seq: u64, data: &[u8]) -> Result<()> {
        if page % PAGE_BYTES != 0 || data.len() as u64 != PAGE_BYTES {
            return Err(Error::Format(format!(
                "delta {page:#x}: not a whole aligned page"
            )));
        }
        let off = self.deltas.put_page(data)?;
        self.delta_entries.push(DeltaEntry {
            page,
            seq,
            data_off: off,
            hash: hash(data),
        });
        Ok(())
    }

    /// Appends an event; returns its sequence number.
    pub fn add_event(&mut self, e: EventRecord) -> u64 {
        self.events.push(e);
        self.events.len() as u64 - 1
    }

    pub fn num_events(&self) -> u64 {
        self.events.len() as u64
    }

    pub fn events_mut(&mut self) -> &mut [EventRecord] {
        &mut self.events
    }

    pub fn add_frame(&mut self, f: FrameEntry) {
        self.frames.push(f);
    }

    pub fn add_golden(&mut self, s: SectionInput) {
        self.golden.push(s);
    }

    pub fn add_gpu_state(&mut self, s: SectionInput) {
        self.gpu_state.push(s);
    }

    pub fn finish(mut self) -> Result<WriteStats> {
        // Indices.
        self.page_entries.sort_by_key(|e| e.addr);
        // Stable sort keeps insertion order within (page, seq); keep the last of each.
        self.delta_entries.sort_by_key(|d| (d.page, d.seq));
        let mut deltas: Vec<DeltaEntry> = Vec::with_capacity(self.delta_entries.len());
        for d in self.delta_entries.drain(..) {
            match deltas.last_mut() {
                Some(l) if l.page == d.page && l.seq == d.seq => *l = d,
                _ => deltas.push(d),
            }
        }
        let mut di = 0usize;
        for e in &mut self.page_entries {
            if di < deltas.len() && deltas[di].page < e.addr {
                return Err(Error::Format(format!(
                    "delta for page {:#x} which is not in the trace",
                    deltas[di].page
                )));
            }
            let first = di;
            while di < deltas.len() && deltas[di].page == e.addr {
                di += 1;
            }
            e.delta_first = if di > first { first as u32 } else { 0 };
            e.delta_count = (di - first) as u32;
            if e.delta_count == 0 {
                e.delta_first = 0;
            }
        }
        if di < deltas.len() {
            return Err(Error::Format(format!(
                "delta for page {:#x} which is not in the trace",
                deltas[di].page
            )));
        }
        if deltas.len() > u32::MAX as usize {
            return Err(Error::Format("too many deltas".into()));
        }
        let dir = self.dir.clone();
        let pages_len = self.pages.finish()?;
        let deltas_len = self.deltas.finish()?;

        let mut pidx = idx_header(
            PAGES_IDX_MAGIC,
            PAGE_ENTRY_BYTES as u32,
            self.page_entries.len() as u64,
        );
        pidx.reserve(self.page_entries.len() * PAGE_ENTRY_BYTES);
        for e in &self.page_entries {
            e.encode(&mut pidx);
        }
        let mut didx = idx_header(
            DELTAS_IDX_MAGIC,
            DELTA_ENTRY_BYTES as u32,
            deltas.len() as u64,
        );
        didx.reserve(deltas.len() * DELTA_ENTRY_BYTES);
        for d in &deltas {
            d.encode(&mut didx);
        }
        let segments = encode_segments(&self.events)?;

        let mut files = Vec::new();
        let mut put_small = |name: &str, bytes: &[u8]| -> Result<()> {
            write_atomic(&dir.join(name), bytes)?;
            files.push(FileInfo {
                name: name.into(),
                size: bytes.len() as u64,
                hash: hash(bytes),
            });
            Ok(())
        };
        put_small(SEGMENTS_FILE, &segments)?;
        put_small(PAGES_IDX_FILE, &pidx)?;
        put_small(DELTAS_IDX_FILE, &didx)?;
        if !self.golden.is_empty() {
            put_small(GOLDEN_FILE, &encode_sections(&self.golden))?;
        }
        if !self.gpu_state.is_empty() {
            put_small(GPU_STATE_FILE, &encode_sections(&self.gpu_state))?;
        }
        files.push(FileInfo {
            name: PAGES_FILE.into(),
            size: pages_len,
            hash: 0,
        });
        files.push(FileInfo {
            name: DELTAS_FILE.into(),
            size: deltas_len,
            hash: 0,
        });
        for k in self.kept_files {
            if !files.iter().any(|f| f.name == k.name) {
                files.push(k);
            }
        }
        let header = Header {
            version: VERSION,
            flags: self.flags,
            source_kind: self.source_kind,
            event_count: self.events.len() as u64,
            page_count: self.page_entries.len() as u64,
            delta_count: deltas.len() as u64,
            frames: self.frames,
            notes: self.notes,
            files,
        };
        let hdr = header.encode();
        write_atomic(&dir.join(HEADER_FILE), &hdr)?;
        Ok(WriteStats {
            events: header.event_count,
            pages: header.page_count,
            zero_pages: self.zero_pages,
            deltas: header.delta_count,
            bytes: header.files.iter().map(|f| f.size).sum::<u64>() + hdr.len() as u64,
        })
    }
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension("tmp-write");
    {
        let mut f = File::create(&tmp).map_err(|e| Error::io(&tmp, e))?;
        f.write_all(bytes).map_err(|e| Error::io(&tmp, e))?;
        f.sync_data().map_err(|e| Error::io(&tmp, e))?;
    }
    std::fs::rename(&tmp, path).map_err(|e| Error::io(path, e))
}

pub(crate) fn encode_segments(events: &[EventRecord]) -> Result<Vec<u8>> {
    let payload_len: usize = events.iter().map(|e| e.payload.len()).sum();
    if payload_len > u32::MAX as usize {
        return Err(Error::Format("event payloads exceed 4 GiB".into()));
    }
    let mut b = Vec::with_capacity(SEGMENTS_HEADER + events.len() * EVENT_BYTES + payload_len);
    b.extend_from_slice(SEGMENTS_MAGIC);
    b.extend_from_slice(&VERSION.to_le_bytes());
    b.extend_from_slice(&(EVENT_BYTES as u32).to_le_bytes());
    b.extend_from_slice(&(events.len() as u64).to_le_bytes());
    b.extend_from_slice(&(payload_len as u64).to_le_bytes());
    b.resize(SEGMENTS_HEADER, 0);
    let mut poff = 0u32;
    for e in events {
        b.extend_from_slice(&e.kind.to_le_bytes());
        b.extend_from_slice(&e.queue.to_le_bytes());
        b.extend_from_slice(&e.flags.to_le_bytes());
        b.extend_from_slice(&e.frame.to_le_bytes());
        b.extend_from_slice(&e.source.to_le_bytes());
        b.extend_from_slice(&e.addr.to_le_bytes());
        b.extend_from_slice(&e.dwords.to_le_bytes());
        b.extend_from_slice(&e.aux.to_le_bytes());
        b.extend_from_slice(&e.time_ns.to_le_bytes());
        b.extend_from_slice(&poff.to_le_bytes());
        b.extend_from_slice(&(e.payload.len() as u32).to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        poff += e.payload.len() as u32;
    }
    for e in events {
        b.extend_from_slice(&e.payload);
    }
    Ok(b)
}

pub(crate) fn encode_sections(records: &[SectionInput]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(SECTION_MAGIC);
    b.extend_from_slice(&VERSION.to_le_bytes());
    b.extend_from_slice(&(records.len() as u32).to_le_bytes());
    b.resize(SECTION_HEADER, 0);
    let table = b.len();
    b.resize(table + records.len() * SECTION_RECORD_BYTES, 0);
    let align = |n: usize| n.div_ceil(PAGE_BYTES as usize) * PAGE_BYTES as usize;
    for (i, r) in records.iter().enumerate() {
        let off = align(b.len());
        b.resize(off, 0);
        b.extend_from_slice(&r.payload);
        let mut rec = Vec::with_capacity(SECTION_RECORD_BYTES);
        rec.extend_from_slice(&r.kind.to_le_bytes());
        rec.extend_from_slice(&r.flags.to_le_bytes());
        rec.extend_from_slice(&r.frame.to_le_bytes());
        rec.extend_from_slice(&0u32.to_le_bytes());
        rec.extend_from_slice(&r.a.to_le_bytes());
        rec.extend_from_slice(&(off as u64).to_le_bytes());
        rec.extend_from_slice(&(r.payload.len() as u64).to_le_bytes());
        rec.extend_from_slice(&hash(&r.payload).to_le_bytes());
        let at = table + i * SECTION_RECORD_BYTES;
        b[at..at + SECTION_RECORD_BYTES].copy_from_slice(&rec);
    }
    b
}
