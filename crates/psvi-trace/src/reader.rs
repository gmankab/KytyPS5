//! Opening a trace: map the files, validate every index (trace files are untrusted input), and
//! read guest memory as of any event through [`TraceMemory`].

use crate::format::*;
use crate::gold::{DataRef, GOLDEN_DATA_FILE, GPU_STATE_DATA_FILE, GoldIndex, check_blob};
use crate::{Error, Result};
use memmap2::Mmap;
use std::borrow::Cow;
use std::fs::File;
use std::path::{Path, PathBuf};

/// Zero page returned for pages whose baseline is all zero.
static ZEROS: [u8; PAGE_BYTES as usize] = [0; PAGE_BYTES as usize];

/// A read-only file: mapped, or empty (zero-length files cannot be mapped everywhere).
pub(crate) enum Bytes {
    Map(Mmap),
    Owned(Vec<u8>),
}

impl std::ops::Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Map(m) => m,
            Bytes::Owned(v) => v,
        }
    }
}

#[allow(unsafe_code)]
pub(crate) fn map_file(path: &Path) -> Result<Bytes> {
    let file = File::open(path).map_err(|e| Error::io(path, e))?;
    let len = file.metadata().map_err(|e| Error::io(path, e))?.len();
    if len == 0 {
        return Ok(Bytes::Owned(Vec::new()));
    }
    // SAFETY: memmap2 requires that the file is not modified while mapped. Trace files are
    // written once (data files are only ever appended to by `add-pages`, which writes beyond
    // the mapped length and replaces the index files by rename, never in place). If another
    // process truncated a file while mapped, accesses could fault (SIGBUS); they cannot read
    // out of bounds, because every access is checked against the length validated at open.
    let map = unsafe { Mmap::map(&file) }.map_err(|e| Error::io(path, e))?;
    Ok(Bytes::Map(map))
}

fn read_small(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).map_err(|e| Error::io(path, e))
}

/// A file named in the header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileInfo {
    pub name: String,
    pub size: u64,
    /// xxh3-64 of the whole file; 0 for data files (checksummed per page).
    pub hash: u64,
}

/// The parsed `trace.hdr`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    pub version: u32,
    pub flags: u32,
    pub source_kind: u32,
    pub event_count: u64,
    pub page_count: u64,
    pub delta_count: u64,
    pub files: Vec<FileInfo>,
    pub frames: Vec<FrameEntry>,
    pub notes: String,
}

impl Header {
    /// Encodes the header (checksum included).
    pub fn encode(&self) -> Vec<u8> {
        let mut h = Vec::new();
        h.extend_from_slice(HEADER_MAGIC);
        h.extend_from_slice(&self.version.to_le_bytes());
        h.extend_from_slice(&0u32.to_le_bytes()); // total length, patched below
        h.extend_from_slice(&(PAGE_BYTES as u32).to_le_bytes());
        h.extend_from_slice(&self.flags.to_le_bytes());
        h.extend_from_slice(&self.event_count.to_le_bytes());
        h.extend_from_slice(&self.page_count.to_le_bytes());
        h.extend_from_slice(&self.delta_count.to_le_bytes());
        h.extend_from_slice(&(self.frames.len() as u32).to_le_bytes());
        h.extend_from_slice(&(self.files.len() as u32).to_le_bytes());
        h.extend_from_slice(&self.source_kind.to_le_bytes());
        h.extend_from_slice(&0u32.to_le_bytes());
        debug_assert_eq!(h.len(), HEADER_FIXED);
        for f in &self.files {
            let mut name = [0u8; 16];
            let n = f.name.len().min(15);
            name[..n].copy_from_slice(&f.name.as_bytes()[..n]);
            h.extend_from_slice(&name);
            h.extend_from_slice(&f.size.to_le_bytes());
            h.extend_from_slice(&f.hash.to_le_bytes());
        }
        for fr in &self.frames {
            h.extend_from_slice(&fr.first_seq.to_le_bytes());
            h.extend_from_slice(&fr.end_seq.to_le_bytes());
            h.extend_from_slice(&fr.source_index.to_le_bytes());
            h.extend_from_slice(&fr.flags.to_le_bytes());
        }
        h.extend_from_slice(&(self.notes.len() as u32).to_le_bytes());
        h.extend_from_slice(self.notes.as_bytes());
        let total = (h.len() + 8) as u32;
        h[12..16].copy_from_slice(&total.to_le_bytes());
        let sum = hash(&h);
        h.extend_from_slice(&sum.to_le_bytes());
        h
    }

    /// Parses and checks a header (bounds-checked; never panics).
    pub fn decode(b: &[u8]) -> Result<Self> {
        let bad = |s: &str| Error::Format(format!("trace.hdr: {s}"));
        if b.len() < HEADER_FIXED + 12 || &b[..8] != HEADER_MAGIC {
            return Err(bad("not a PSVI trace header"));
        }
        let version = u32_at(b, 8);
        if version != VERSION {
            return Err(bad(&format!(
                "version {version}, this reader knows {VERSION}"
            )));
        }
        let total = u32_at(b, 12) as usize;
        if total != b.len() {
            return Err(bad("length mismatch"));
        }
        let sum = u64_at(b, total - 8);
        if hash(&b[..total - 8]) != sum {
            return Err(Error::Checksum("trace.hdr".into()));
        }
        if u32_at(b, 16) as u64 != PAGE_BYTES {
            return Err(bad("unsupported page size"));
        }
        let flags = u32_at(b, 20);
        let event_count = u64_at(b, 24);
        let page_count = u64_at(b, 32);
        let delta_count = u64_at(b, 40);
        let frame_count = u32_at(b, 48) as usize;
        let file_count = u32_at(b, 52) as usize;
        let source_kind = u32_at(b, 56);
        let body = &b[..total - 8];
        let files_end = file_count
            .checked_mul(FILE_ENTRY_BYTES)
            .and_then(|n| n.checked_add(HEADER_FIXED))
            .filter(|&e| e <= body.len())
            .ok_or_else(|| bad("file table truncated"))?;
        let mut files = Vec::with_capacity(file_count);
        for i in 0..file_count {
            let e = &body
                [HEADER_FIXED + i * FILE_ENTRY_BYTES..HEADER_FIXED + (i + 1) * FILE_ENTRY_BYTES];
            let name_len = e[..16].iter().position(|&c| c == 0).unwrap_or(16);
            let name =
                std::str::from_utf8(&e[..name_len]).map_err(|_| bad("file name not UTF-8"))?;
            if name.is_empty() || name.contains(['/', '\\']) || name.starts_with('.') {
                return Err(bad("bad file name"));
            }
            files.push(FileInfo {
                name: name.to_string(),
                size: u64_at(e, 16),
                hash: u64_at(e, 24),
            });
        }
        let frames_end = frame_count
            .checked_mul(FRAME_ENTRY_BYTES)
            .and_then(|n| n.checked_add(files_end))
            .filter(|&e| e + 4 <= body.len())
            .ok_or_else(|| bad("frame table truncated"))?;
        let mut frames = Vec::with_capacity(frame_count);
        for i in 0..frame_count {
            let e = &body[files_end + i * FRAME_ENTRY_BYTES..];
            let f = FrameEntry {
                first_seq: u64_at(e, 0),
                end_seq: u64_at(e, 8),
                source_index: u32_at(e, 16),
                flags: u32_at(e, 20),
            };
            if f.first_seq > f.end_seq || f.end_seq > event_count {
                return Err(bad("frame out of range"));
            }
            frames.push(f);
        }
        let notes_len = u32_at(body, frames_end) as usize;
        let notes = body
            .get(frames_end + 4..)
            .filter(|n| n.len() == notes_len)
            .ok_or_else(|| bad("notes length mismatch"))?;
        let notes = String::from_utf8(notes.to_vec()).map_err(|_| bad("notes not UTF-8"))?;
        Ok(Self {
            version,
            flags,
            source_kind,
            event_count,
            page_count,
            delta_count,
            files,
            frames,
            notes,
        })
    }

    pub fn file(&self, name: &str) -> Option<&FileInfo> {
        self.files.iter().find(|f| f.name == name)
    }
}

/// One intake event of the `segments` file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Event<'t> {
    pub seq: u64,
    pub kind: u16,
    pub queue: u16,
    pub flags: u32,
    pub frame: u32,
    /// Index of the source record (capture call index).
    pub source: u32,
    pub addr: u64,
    pub dwords: u64,
    pub aux: u64,
    pub time_ns: u64,
    pub payload: &'t [u8],
}

/// Plain event fields for writing (payload owned).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EventRecord {
    pub kind: u16,
    pub queue: u16,
    pub flags: u32,
    pub frame: u32,
    pub source: u32,
    pub addr: u64,
    pub dwords: u64,
    pub aux: u64,
    pub time_ns: u64,
    pub payload: Vec<u8>,
}

impl Event<'_> {
    pub fn to_record(&self) -> EventRecord {
        EventRecord {
            kind: self.kind,
            queue: self.queue,
            flags: self.flags,
            frame: self.frame,
            source: self.source,
            addr: self.addr,
            dwords: self.dwords,
            aux: self.aux,
            time_ns: self.time_ns,
            payload: self.payload.to_vec(),
        }
    }
}

/// A parsed section container.
pub struct Sections {
    bytes: Bytes,
    records: Vec<SectionRecord>,
}

impl Sections {
    pub(crate) fn parse(bytes: Bytes, name: &str) -> Result<Self> {
        let bad = |s: &str| Error::Format(format!("{name}: {s}"));
        let b: &[u8] = &bytes;
        if b.len() < SECTION_HEADER || &b[..8] != SECTION_MAGIC || u32_at(b, 8) != VERSION {
            return Err(bad("not a section container"));
        }
        let count = u32_at(b, 12) as usize;
        let table_end = count
            .checked_mul(SECTION_RECORD_BYTES)
            .and_then(|n| n.checked_add(SECTION_HEADER))
            .filter(|&e| e <= b.len())
            .ok_or_else(|| bad("record table truncated"))?;
        let mut records = Vec::with_capacity(count);
        for i in 0..count {
            let r = &b[SECTION_HEADER + i * SECTION_RECORD_BYTES..table_end];
            let rec = SectionRecord {
                kind: u32_at(r, 0),
                flags: u32_at(r, 4),
                frame: u32_at(r, 8),
                a: u64_at(r, 16),
                offset: u64_at(r, 24),
                len: u64_at(r, 32),
                hash: u64_at(r, 40),
            };
            let end = rec
                .offset
                .checked_add(rec.len)
                .ok_or_else(|| bad("record overflows"))?;
            if rec.offset < table_end as u64 || end > b.len() as u64 {
                return Err(bad("record out of bounds"));
            }
            records.push(rec);
        }
        Ok(Self { bytes, records })
    }

    pub fn records(&self) -> &[SectionRecord] {
        &self.records
    }

    /// The payload of record `i` (bounds validated at open).
    pub fn payload(&self, i: usize) -> Option<&[u8]> {
        let r = self.records.get(i)?;
        self.bytes
            .get(r.offset as usize..(r.offset + r.len) as usize)
    }

    /// Checks every record's payload hash.
    pub fn verify(&self) -> Result<()> {
        for (i, r) in self.records.iter().enumerate() {
            if self.payload(i).map(hash) != Some(r.hash) {
                return Err(Error::Checksum(format!("section record {i}")));
            }
        }
        Ok(())
    }

    /// The first image record for `frame` (or any frame if `None`).
    pub fn image(&self, frame: Option<u32>) -> Option<Image<'_>> {
        let i = self
            .records
            .iter()
            .position(|r| r.kind == section_kind::IMAGE && frame.is_none_or(|f| f == r.frame))?;
        let p = self.payload(i)?;
        if p.len() < IMAGE_SUBHEADER {
            return None;
        }
        let (width, height, stride, format) =
            (u32_at(p, 0), u32_at(p, 4), u32_at(p, 8), u32_at(p, 12));
        let need = u64::from(stride).checked_mul(u64::from(height))?;
        let pixels = &p[IMAGE_SUBHEADER..];
        if format != IMAGE_FORMAT_RGBA8
            || (pixels.len() as u64) < need
            || u64::from(stride) < u64::from(width) * 4
        {
            return None;
        }
        Some(Image {
            frame: self.records[i].frame,
            width,
            height,
            stride,
            rgba8: &pixels[..need as usize],
        })
    }
}

/// A golden reference image.
#[derive(Clone, Copy, Debug)]
pub struct Image<'a> {
    pub frame: u32,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub rgba8: &'a [u8],
}

/// Options for [`Trace::open_with`].
#[derive(Clone, Copy, Debug, Default)]
pub struct OpenOptions {
    /// Also hash every page and delta (reads all data; seconds per GB).
    pub verify_data: bool,
}

/// An open trace. `Sync`: share by reference between threads.
pub struct Trace {
    dir: PathBuf,
    header: Header,
    segments: Bytes,
    payload_start: usize,
    pages_idx: Bytes,
    pages: Bytes,
    deltas_idx: Bytes,
    deltas: Bytes,
    golden: Option<Sections>,
    gpu_state: Option<Sections>,
    gpu_state_data: Option<Bytes>,
    golden_data: Option<Bytes>,
    gold: GoldIndex,
    /// Page index ranges per 2 MiB guest region (`addr >> REGION_SHIFT`): page lookups binary
    /// search only within their region (at most 512 entries) instead of the whole index.
    regions: RegionIndex,
}

const REGION_SHIFT: u32 = 21;

/// (first, end) page-index range per guest region, keyed by region number.
type RegionIndex =
    std::collections::HashMap<u64, (u64, u64), std::hash::BuildHasherDefault<RegionHasher>>;

/// A multiplicative hasher for region numbers (well distributed integers; no DoS concern for
/// an index built from a validated, sorted file).
#[derive(Default)]
struct RegionHasher(u64);

impl std::hash::Hasher for RegionHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(b)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (v ^ (v >> 29)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

fn build_regions(pages_idx: &[u8], count: u64) -> RegionIndex {
    let mut m = RegionIndex::default();
    let mut i = 0u64;
    while i < count {
        let r = u64_at(pages_idx, IDX_HEADER + i as usize * PAGE_ENTRY_BYTES) >> REGION_SHIFT;
        let start = i;
        while i < count
            && u64_at(pages_idx, IDX_HEADER + i as usize * PAGE_ENTRY_BYTES) >> REGION_SHIFT == r
        {
            i += 1;
        }
        m.insert(r, (start, i));
    }
    m
}

impl std::fmt::Debug for Trace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Trace")
            .field("events", &self.header.event_count)
            .field("pages", &self.header.page_count)
            .field("deltas", &self.header.delta_count)
            .field("frames", &self.header.frames.len())
            .finish()
    }
}

/// Where a page's bytes live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Loc {
    Zero,
    Pages(u64),
    Deltas(u64),
}

impl Trace {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        Self::open_with(dir, OpenOptions::default())
    }

    pub fn open_with(dir: impl AsRef<Path>, opts: OpenOptions) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let header = Header::decode(&read_small(&dir.join(HEADER_FILE))?)?;
        let load = |name: &str, small: bool| -> Result<Bytes> {
            let info = header
                .file(name)
                .ok_or_else(|| Error::Format(format!("header names no file {name}")))?;
            let path = dir.join(name);
            let bytes = if small {
                Bytes::Owned(read_small(&path)?)
            } else {
                map_file(&path)?
            };
            if bytes.len() as u64 != info.size {
                return Err(Error::Format(format!(
                    "{name}: size {} but header says {}",
                    bytes.len(),
                    info.size
                )));
            }
            if info.hash != 0 && hash(&bytes) != info.hash {
                return Err(Error::Checksum(name.to_string()));
            }
            Ok(bytes)
        };
        // Index files are checksummed whole (they are small relative to the data); the data
        // files are mapped and checked per page on demand.
        let segments = load(SEGMENTS_FILE, false)?;
        let pages_idx = load(PAGES_IDX_FILE, false)?;
        let deltas_idx = load(DELTAS_IDX_FILE, false)?;
        let pages = load(PAGES_FILE, false)?;
        let deltas = load(DELTAS_FILE, false)?;
        let golden = match header.file(GOLDEN_FILE) {
            Some(_) => Some(Sections::parse(load(GOLDEN_FILE, false)?, GOLDEN_FILE)?),
            None => None,
        };
        let gpu_state = match header.file(GPU_STATE_FILE) {
            Some(_) => Some(Sections::parse(
                load(GPU_STATE_FILE, false)?,
                GPU_STATE_FILE,
            )?),
            None => None,
        };
        let gpu_state_data = match header.file(GPU_STATE_DATA_FILE) {
            Some(_) => Some(load(GPU_STATE_DATA_FILE, false)?),
            None => None,
        };
        let golden_data = match header.file(GOLDEN_DATA_FILE) {
            Some(_) => Some(load(GOLDEN_DATA_FILE, false)?),
            None => None,
        };
        fn recs(s: &Option<Sections>) -> Vec<(u32, &[u8])> {
            s.as_ref().map_or(Vec::new(), |s| {
                (0..s.records().len())
                    .filter_map(|i| Some((s.records()[i].kind, s.payload(i)?)))
                    .collect()
            })
        }
        let gold = GoldIndex::build(
            recs(&gpu_state).into_iter(),
            recs(&golden).into_iter(),
            gpu_state_data.as_ref().map_or(0, |b| b.len() as u64),
            golden_data.as_ref().map_or(0, |b| b.len() as u64),
        )?;
        let payload_start = validate_segments(&segments, header.event_count)?;
        validate_indices(&header, &pages_idx, &pages, &deltas_idx, &deltas)?;
        let regions = build_regions(&pages_idx, header.page_count);
        let t = Self {
            dir,
            header,
            segments,
            payload_start,
            pages_idx,
            pages,
            deltas_idx,
            deltas,
            golden,
            gpu_state,
            gpu_state_data,
            golden_data,
            gold,
            regions,
        };
        if opts.verify_data {
            t.verify_data()?;
        }
        Ok(t)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    pub fn frames(&self) -> &[FrameEntry] {
        &self.header.frames
    }

    pub fn num_events(&self) -> u64 {
        self.header.event_count
    }

    pub fn num_pages(&self) -> u64 {
        self.header.page_count
    }

    pub fn num_deltas(&self) -> u64 {
        self.header.delta_count
    }

    pub fn golden(&self) -> Option<&Sections> {
        self.golden.as_ref()
    }

    pub fn gpu_state(&self) -> Option<&Sections> {
        self.gpu_state.as_ref()
    }

    /// The decoded GPU-state images and golden passes (empty when the trace has none).
    pub fn gold(&self) -> &GoldIndex {
        &self.gold
    }

    /// The bytes of a GPU-state blob (a borrowed view into the mapped `gpu-state.dat`).
    pub fn gpu_state_bytes(&self, d: &DataRef) -> Option<&[u8]> {
        blob(self.gpu_state_data.as_ref(), d)
    }

    /// The bytes of a golden blob (a borrowed view into the mapped `golden.dat`).
    pub fn golden_bytes(&self, d: &DataRef) -> Option<&[u8]> {
        blob(self.golden_data.as_ref(), d)
    }

    /// Hashes every gold blob once against its reference (seconds per GB).
    pub fn verify_gold_data(&self) -> Result<u64> {
        let mut seen = std::collections::HashSet::new();
        let mut bytes = 0u64;
        for (file, d) in self.gold.data_refs() {
            if !seen.insert((file, d.offset, d.bytes, d.hash)) {
                continue;
            }
            let (data, what) = if file == 0 {
                (self.gpu_state_bytes(&d), "gpu-state")
            } else {
                (self.golden_bytes(&d), "golden")
            };
            check_blob(data, &d, what)?;
            bytes += d.bytes;
        }
        Ok(bytes)
    }

    /// Total bytes of the trace files.
    pub fn file_bytes(&self) -> u64 {
        self.header.files.iter().map(|f| f.size).sum::<u64>()
    }

    /// The event with sequence number `seq`.
    pub fn event(&self, seq: u64) -> Option<Event<'_>> {
        if seq >= self.header.event_count {
            return None;
        }
        let o = SEGMENTS_HEADER + seq as usize * EVENT_BYTES;
        let e = self.segments.get(o..o + EVENT_BYTES)?;
        let (poff, plen) = (u32_at(e, 48) as usize, u32_at(e, 52) as usize);
        let payload = self
            .segments
            .get(self.payload_start + poff..self.payload_start + poff + plen)?;
        Some(Event {
            seq,
            kind: u16_at(e, 0),
            queue: u16_at(e, 2),
            flags: u32_at(e, 4),
            frame: u32_at(e, 8),
            source: u32_at(e, 12),
            addr: u64_at(e, 16),
            dwords: u64_at(e, 24),
            aux: u64_at(e, 32),
            time_ns: u64_at(e, 40),
            payload,
        })
    }

    pub fn events(&self) -> impl Iterator<Item = Event<'_>> + '_ {
        (0..self.header.event_count).filter_map(move |s| self.event(s))
    }

    /// Page entry `i` in address order.
    pub fn page_entry(&self, i: u64) -> Option<PageEntry> {
        if i >= self.header.page_count {
            return None;
        }
        let o = IDX_HEADER + i as usize * PAGE_ENTRY_BYTES;
        self.pages_idx
            .get(o..o + PAGE_ENTRY_BYTES)
            .map(PageEntry::decode)
    }

    pub fn delta_entry(&self, i: u64) -> Option<DeltaEntry> {
        if i >= self.header.delta_count {
            return None;
        }
        let o = IDX_HEADER + i as usize * DELTA_ENTRY_BYTES;
        self.deltas_idx
            .get(o..o + DELTA_ENTRY_BYTES)
            .map(DeltaEntry::decode)
    }

    fn page_addr(&self, i: u64) -> u64 {
        u64_at(&self.pages_idx, IDX_HEADER + i as usize * PAGE_ENTRY_BYTES)
    }

    /// The entry of the page at `page` (page-aligned), if recorded.
    pub fn find_page(&self, page: u64) -> Option<PageEntry> {
        let (mut lo, mut hi) = *self.regions.get(&(page >> REGION_SHIFT))?;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.page_addr(mid).cmp(&page) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return self.page_entry(mid),
            }
        }
        None
    }

    /// Where the bytes of page `e` live as of event `seq`.
    fn locate(&self, e: &PageEntry, seq: u64) -> Loc {
        if e.delta_count > 0 {
            // Newest delta with delta.seq <= seq.
            let first = u64::from(e.delta_first);
            let (mut lo, mut hi) = (0u64, u64::from(e.delta_count));
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let s = u64_at(
                    &self.deltas_idx,
                    IDX_HEADER + (first + mid) as usize * DELTA_ENTRY_BYTES + 8,
                );
                if s <= seq { lo = mid + 1 } else { hi = mid }
            }
            if lo > 0 {
                let off = u64_at(
                    &self.deltas_idx,
                    IDX_HEADER + (first + lo - 1) as usize * DELTA_ENTRY_BYTES + 16,
                );
                return Loc::Deltas(off);
            }
        }
        if e.data_off == ZERO_PAGE {
            Loc::Zero
        } else {
            Loc::Pages(e.data_off)
        }
    }

    fn loc_bytes(&self, loc: Loc) -> &[u8] {
        let p = PAGE_BYTES as usize;
        // Offsets were validated at open; `get` keeps this panic-free regardless.
        match loc {
            Loc::Zero => &ZEROS,
            Loc::Pages(o) => self.pages.get(o as usize..o as usize + p).unwrap_or(&ZEROS),
            Loc::Deltas(o) => self
                .deltas
                .get(o as usize..o as usize + p)
                .unwrap_or(&ZEROS),
        }
    }

    /// Guest memory as of event `seq` (all deltas with `seq <= seq` applied). Free to create.
    pub fn memory_at(&self, seq: u64) -> TraceMemory<'_> {
        TraceMemory { trace: self, seq }
    }

    /// Memory at the start of frame `i`.
    pub fn memory_at_frame(&self, i: usize) -> Option<TraceMemory<'_>> {
        self.header
            .frames
            .get(i)
            .map(|f| self.memory_at(f.first_seq))
    }

    /// Hashes every page and delta against its index entry.
    pub fn verify_data(&self) -> Result<()> {
        for i in 0..self.header.page_count {
            let e = self
                .page_entry(i)
                .ok_or_else(|| Error::Format("page index".into()))?;
            if e.data_off != ZERO_PAGE && hash(self.loc_bytes(Loc::Pages(e.data_off))) != e.hash {
                return Err(Error::Checksum(format!("page {:#x}", e.addr)));
            }
        }
        for i in 0..self.header.delta_count {
            let d = self
                .delta_entry(i)
                .ok_or_else(|| Error::Format("delta index".into()))?;
            if hash(self.loc_bytes(Loc::Deltas(d.data_off))) != d.hash {
                return Err(Error::Checksum(format!(
                    "delta of page {:#x} at seq {}",
                    d.page, d.seq
                )));
            }
        }
        if let Some(g) = &self.golden {
            g.verify()?;
        }
        if let Some(g) = &self.gpu_state {
            g.verify()?;
        }
        self.verify_gold_data()?;
        Ok(())
    }
}

fn blob<'a>(file: Option<&'a Bytes>, d: &DataRef) -> Option<&'a [u8]> {
    if !d.is_some() {
        return None;
    }
    let start = usize::try_from(d.offset).ok()?;
    let end = start.checked_add(usize::try_from(d.bytes).ok()?)?;
    file?.get(start..end)
}

fn validate_segments(seg: &[u8], event_count: u64) -> Result<usize> {
    let bad = |s: &str| Error::Format(format!("segments: {s}"));
    if seg.len() < SEGMENTS_HEADER || &seg[..8] != SEGMENTS_MAGIC || u32_at(seg, 8) != VERSION {
        return Err(bad("not a segments file"));
    }
    if u32_at(seg, 12) as usize != EVENT_BYTES || u64_at(seg, 16) != event_count {
        return Err(bad("event size or count mismatch"));
    }
    let payload_start = usize::try_from(event_count)
        .ok()
        .and_then(|n| n.checked_mul(EVENT_BYTES))
        .and_then(|n| n.checked_add(SEGMENTS_HEADER))
        .filter(|&e| e <= seg.len())
        .ok_or_else(|| bad("events truncated"))?;
    let payload_len = u64_at(seg, 24);
    if payload_start as u64 + payload_len != seg.len() as u64 {
        return Err(bad("payload length mismatch"));
    }
    for i in 0..event_count as usize {
        let e = &seg[SEGMENTS_HEADER + i * EVENT_BYTES..];
        let end = u64::from(u32_at(e, 48)) + u64::from(u32_at(e, 52));
        if end > payload_len {
            return Err(bad(&format!("event {i} payload out of bounds")));
        }
    }
    Ok(payload_start)
}

fn validate_indices(
    h: &Header,
    pidx: &[u8],
    pages: &[u8],
    didx: &[u8],
    deltas: &[u8],
) -> Result<()> {
    let check_idx =
        |b: &[u8], magic: &[u8; 8], entry: usize, count: u64, name: &str| -> Result<()> {
            if b.len() < IDX_HEADER
                || &b[..8] != magic
                || u32_at(b, 8) != VERSION
                || u32_at(b, 12) as usize != entry
                || u64_at(b, 16) != count
                || (b.len() - IDX_HEADER) as u64 != count.saturating_mul(entry as u64)
            {
                return Err(Error::Format(format!("{name}: bad header or length")));
            }
            Ok(())
        };
    check_idx(
        pidx,
        PAGES_IDX_MAGIC,
        PAGE_ENTRY_BYTES,
        h.page_count,
        PAGES_IDX_FILE,
    )?;
    check_idx(
        didx,
        DELTAS_IDX_MAGIC,
        DELTA_ENTRY_BYTES,
        h.delta_count,
        DELTAS_IDX_FILE,
    )?;
    let in_file = |off: u64, len: usize| {
        off % PAGE_BYTES == 0 && off.checked_add(PAGE_BYTES).is_some_and(|e| e <= len as u64)
    };
    let mut prev: Option<u64> = None;
    let mut next_delta = 0u64;
    for i in 0..h.page_count as usize {
        let e = PageEntry::decode(&pidx[IDX_HEADER + i * PAGE_ENTRY_BYTES..]);
        let bad = |s: &str| Error::Format(format!("pages.idx entry {i} ({:#x}): {s}", e.addr));
        if e.addr % PAGE_BYTES != 0 || e.addr.checked_add(PAGE_BYTES).is_none() {
            return Err(bad("address not page-aligned"));
        }
        if prev.is_some_and(|p| p >= e.addr) {
            return Err(bad("not sorted"));
        }
        prev = Some(e.addr);
        if e.data_off != ZERO_PAGE && !in_file(e.data_off, pages.len()) {
            return Err(bad("data out of bounds"));
        }
        // Delta ranges tile deltas.idx in page order.
        if u64::from(e.delta_first) != next_delta && e.delta_count > 0 {
            return Err(bad("delta range not contiguous"));
        }
        let mut last_seq = None;
        for k in 0..u64::from(e.delta_count) {
            let j = next_delta + k;
            if j >= h.delta_count {
                return Err(bad("delta range out of bounds"));
            }
            let d = DeltaEntry::decode(&didx[IDX_HEADER + j as usize * DELTA_ENTRY_BYTES..]);
            if d.page != e.addr
                || last_seq.is_some_and(|s| s >= d.seq)
                || !in_file(d.data_off, deltas.len())
            {
                return Err(bad("bad delta entry"));
            }
            last_seq = Some(d.seq);
        }
        next_delta += u64::from(e.delta_count);
    }
    if next_delta != h.delta_count {
        return Err(Error::Format(
            "deltas.idx: entries not owned by any page".into(),
        ));
    }
    Ok(())
}

/// Why a trace memory read failed: the page is not in the trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("guest address {addr:#x} is not recorded in the trace")]
pub struct NotRecorded {
    pub addr: u64,
}

/// Guest memory as of one event: baseline pages plus every delta up to that event. `Copy`,
/// `Sync`, no state: seeking is free and stepping is changing `seq`.
#[derive(Clone, Copy)]
pub struct TraceMemory<'t> {
    trace: &'t Trace,
    seq: u64,
}

impl std::fmt::Debug for TraceMemory<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TraceMemory")
            .field("seq", &self.seq)
            .finish()
    }
}

impl<'t> TraceMemory<'t> {
    pub fn seq(&self) -> u64 {
        self.seq
    }

    pub fn trace(&self) -> &'t Trace {
        self.trace
    }

    /// The same view `n` events later.
    pub fn step(self, n: u64) -> Self {
        Self {
            trace: self.trace,
            seq: self.seq.saturating_add(n),
        }
    }

    pub fn at(self, seq: u64) -> Self {
        Self {
            trace: self.trace,
            seq,
        }
    }

    fn page_loc(&self, page: u64) -> std::result::Result<Loc, NotRecorded> {
        let e = self
            .trace
            .find_page(page)
            .ok_or(NotRecorded { addr: page })?;
        Ok(self.trace.locate(&e, self.seq))
    }

    /// The 4 KiB page at `page` (page-aligned address), borrowed from the mapping.
    pub fn page(&self, page: u64) -> std::result::Result<&'t [u8], NotRecorded> {
        let loc = self.page_loc(page & !(PAGE_BYTES - 1))?;
        Ok(self.trace.loc_bytes(loc))
    }

    pub fn read(&self, addr: u64, out: &mut [u8]) -> std::result::Result<(), NotRecorded> {
        let mut done = 0usize;
        while done < out.len() {
            let a = addr
                .checked_add(done as u64)
                .ok_or(NotRecorded { addr: u64::MAX })?;
            let page = a & !(PAGE_BYTES - 1);
            let off = (a - page) as usize;
            let n = (PAGE_BYTES as usize - off).min(out.len() - done);
            let bytes = self.page(page).map_err(|_| NotRecorded { addr: a })?;
            out[done..done + n].copy_from_slice(&bytes[off..off + n]);
            done += n;
        }
        Ok(())
    }

    /// `len` bytes at `addr`: borrowed when they lie in one page or in pages stored back to back
    /// in one file, else copied.
    pub fn view(&self, addr: u64, len: usize) -> std::result::Result<Cow<'t, [u8]>, NotRecorded> {
        if len == 0 {
            return Ok(Cow::Borrowed(&[]));
        }
        let last = addr
            .checked_add(len as u64 - 1)
            .ok_or(NotRecorded { addr: u64::MAX })?;
        let first_page = addr & !(PAGE_BYTES - 1);
        let off = (addr - first_page) as usize;
        let loc = self.page_loc(first_page)?;
        if last < first_page + PAGE_BYTES {
            return Ok(Cow::Borrowed(&self.trace.loc_bytes(loc)[off..off + len]));
        }
        // Several pages: borrowed if each is the next page of the same file.
        let contiguous_from = match loc {
            Loc::Pages(o) => Some((true, o)),
            Loc::Deltas(o) => Some((false, o)),
            Loc::Zero => None,
        };
        if let Some((in_pages, start)) = contiguous_from {
            let mut ok = true;
            let mut p = first_page + PAGE_BYTES;
            let mut expect = start + PAGE_BYTES;
            while p <= last {
                let l = self.page_loc(p).map_err(|_| NotRecorded { addr: p })?;
                let same = match l {
                    Loc::Pages(o) => in_pages && o == expect,
                    Loc::Deltas(o) => !in_pages && o == expect,
                    Loc::Zero => false,
                };
                if !same {
                    ok = false;
                    break;
                }
                p += PAGE_BYTES;
                expect += PAGE_BYTES;
            }
            if ok {
                let file: &'t [u8] = if in_pages {
                    &self.trace.pages
                } else {
                    &self.trace.deltas
                };
                let s = start as usize + off;
                if let Some(b) = file.get(s..s + len) {
                    return Ok(Cow::Borrowed(b));
                }
            }
        }
        let mut v = vec![0u8; len];
        self.read(addr, &mut v)?;
        Ok(Cow::Owned(v))
    }

    pub fn read_u32(&self, addr: u64) -> std::result::Result<u32, NotRecorded> {
        let mut b = [0u8; 4];
        self.read(addr, &mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    pub fn read_u64(&self, addr: u64) -> std::result::Result<u64, NotRecorded> {
        let mut b = [0u8; 8];
        self.read(addr, &mut b)?;
        Ok(u64::from_le_bytes(b))
    }
}
