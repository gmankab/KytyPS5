//! Trace format: round trip, memory-as-of-event semantics, views, and robustness against
//! corrupt or arbitrary files (property style, deterministic PRNG: nothing may panic).

use psvi_trace::format::{self, PAGE_BYTES};
use psvi_trace::{EventRecord, FrameEntry, OpenOptions, SectionInput, Trace, TraceWriter};
use std::path::{Path, PathBuf};

fn tmp(name: &str) -> PathBuf {
    let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("psvi-trace-tests")
        .join(name);
    let _ = std::fs::remove_dir_all(&p);
    p
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn page(fill: u8) -> Vec<u8> {
    (0..PAGE_BYTES as usize)
        .map(|i| fill.wrapping_add((i % 7) as u8))
        .collect()
}

/// A trace with 4 baseline pages (one zero, three contiguous), deltas, events, frames, golden.
fn sample(dir: &Path) -> Trace {
    let mut w = TraceWriter::create(dir).unwrap();
    // Index order is sorted at finish (0x9000 first on purpose); data stays in add order.
    w.add_page(0x9000, &vec![0; PAGE_BYTES as usize]).unwrap();
    w.add_page(0x1000, &page(1)).unwrap();
    w.add_page(0x2000, &page(2)).unwrap();
    w.add_page(0x3000, &page(3)).unwrap();
    w.add_delta(0x2000, 2, &page(20)).unwrap();
    w.add_delta(0x2000, 5, &page(50)).unwrap();
    w.add_delta(0x2000, 5, &page(51)).unwrap(); // same seq: the later one wins
    w.add_delta(0x9000, 1, &page(90)).unwrap();
    for k in 0..8u16 {
        w.add_event(EventRecord {
            kind: k % 4 + 1,
            addr: u64::from(k) * 16,
            payload: vec![k as u8; k as usize],
            ..Default::default()
        });
    }
    w.add_frame(FrameEntry {
        first_seq: 0,
        end_seq: 4,
        source_index: 0,
        flags: 0,
    });
    w.add_frame(FrameEntry {
        first_seq: 4,
        end_seq: 8,
        source_index: 1,
        flags: 0,
    });
    w.add_golden(SectionInput::image(1, 2, 2, &[1u8; 16]));
    w.set_notes("{\"test\":true}");
    let st = w.finish().unwrap();
    assert_eq!(
        (st.pages, st.zero_pages, st.deltas, st.events),
        (4, 1, 3, 8)
    );
    Trace::open_with(dir, OpenOptions { verify_data: true }).unwrap()
}

#[test]
fn round_trip_and_memory_semantics() {
    let dir = tmp("roundtrip");
    let t = sample(&dir);
    assert_eq!(t.num_events(), 8);
    assert_eq!(t.frames().len(), 2);
    assert_eq!(t.header().notes, "{\"test\":true}");
    let e = t.event(3).unwrap();
    assert_eq!((e.kind, e.addr, e.payload), (4, 48, &[3u8; 3][..]));
    assert!(t.event(8).is_none());
    // Memory as of each event.
    let m = |s| t.memory_at(s);
    assert_eq!(m(0).page(0x2000).unwrap(), &page(2)[..]);
    assert_eq!(m(1).page(0x2000).unwrap(), &page(2)[..]);
    assert_eq!(m(2).page(0x2000).unwrap(), &page(20)[..]);
    assert_eq!(m(4).page(0x2000).unwrap(), &page(20)[..]);
    assert_eq!(m(5).page(0x2000).unwrap(), &page(51)[..]);
    assert_eq!(m(u64::MAX).page(0x2000).unwrap(), &page(51)[..]);
    assert_eq!(m(0).page(0x9000).unwrap(), &[0u8; 4096][..]);
    assert_eq!(m(1).page(0x9000).unwrap(), &page(90)[..]);
    assert!(m(0).page(0x4000).is_err());
    assert_eq!(m(3).step(2).seq(), 5);
    // Reads across pages and views.
    let mut b = vec![0u8; 8];
    m(0).read(0x1ffc, &mut b).unwrap();
    assert_eq!(&b[..4], &page(1)[4092..]);
    assert_eq!(&b[4..], &page(2)[..4]);
    assert!(m(0).read(0x3ffc, &mut b).is_err()); // runs into 0x4000
    assert!(m(0).read(u64::MAX - 3, &mut b).is_err());
    // 0x1000..0x4000 at seq 0: baseline pages stored back to back -> borrowed.
    let v = m(0).view(0x1800, 0x2000).unwrap();
    assert!(matches!(v, std::borrow::Cow::Borrowed(_)));
    let mut expect = page(1)[0x800..].to_vec();
    expect.extend_from_slice(&page(2));
    expect.extend_from_slice(&page(3)[..0x800]);
    assert_eq!(&v[..], &expect[..]);
    // At seq 2 the middle page comes from deltas -> copied, still correct.
    let v = m(2).view(0x1800, 0x2000).unwrap();
    assert!(matches!(v, std::borrow::Cow::Owned(_)));
    assert_eq!(&v[0x800..0x1800], &page(20)[..]);
    assert_eq!(m(0).view(0x1000, 0).unwrap().len(), 0);
    // Golden.
    let img = t.golden().unwrap().image(Some(1)).unwrap();
    assert_eq!((img.width, img.height, img.rgba8.len()), (2, 2, 16));
    assert!(t.golden().unwrap().image(Some(0)).is_none());
    assert!(
        TraceWriter::create(&dir).is_err(),
        "refuses a non-empty directory"
    );
}

#[test]
fn append_pages_keeps_everything_else() {
    let dir = tmp("append");
    drop(sample(&dir));
    let mut w = TraceWriter::append(&dir).unwrap();
    assert!(w.has_page(0x1000));
    assert!(w.add_page(0x1000, &page(9)).is_err());
    w.add_page(0x5000, &page(5)).unwrap();
    w.add_delta(0x5000, 3, &page(55)).unwrap();
    w.finish().unwrap();
    let t = Trace::open_with(&dir, OpenOptions { verify_data: true }).unwrap();
    assert_eq!(t.num_pages(), 5);
    assert_eq!(t.num_events(), 8);
    assert_eq!(t.memory_at(2).page(0x5000).unwrap(), &page(5)[..]);
    assert_eq!(t.memory_at(3).page(0x5000).unwrap(), &page(55)[..]);
    assert_eq!(t.memory_at(5).page(0x2000).unwrap(), &page(51)[..]);
    assert!(t.golden().unwrap().image(None).is_some());
    assert_ne!(t.header().flags & format::header_flags::PAGES_EXTENDED, 0);
}

#[test]
fn writer_rejects_bad_input() {
    let dir = tmp("reject");
    let mut w = TraceWriter::create(&dir).unwrap();
    assert!(w.add_page(0x1001, &page(1)).is_err());
    assert!(w.add_page(0x1000, &page(1)[..100]).is_err());
    w.add_delta(0x7000, 1, &page(1)).unwrap();
    assert!(
        w.finish().is_err(),
        "a delta for a page that is not in the trace"
    );
}

/// Every byte flip of every file is detected or harmless: open never panics, and if it opens,
/// reads never panic.
#[test]
fn corruption_never_panics() {
    let dir = tmp("corrupt-src");
    drop(sample(&dir));
    let files: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    let mut rng = Rng(0x1234_5678);
    let work = tmp("corrupt-work");
    for round in 0..300 {
        let _ = std::fs::remove_dir_all(&work);
        std::fs::create_dir_all(&work).unwrap();
        for f in &files {
            std::fs::copy(dir.join(f), work.join(f)).unwrap();
        }
        let victim = &files[rng.below(files.len() as u64) as usize];
        let mut b = std::fs::read(work.join(victim)).unwrap();
        match round % 3 {
            0 if !b.is_empty() => {
                let i = rng.below(b.len() as u64) as usize;
                b[i] ^= 1 << rng.below(8);
            }
            1 => b.truncate(rng.below(b.len() as u64 + 1) as usize),
            _ => b.extend((0..rng.below(64)).map(|_| rng.next() as u8)),
        }
        std::fs::write(work.join(victim), &b).unwrap();
        if let Ok(t) = Trace::open_with(
            &work,
            OpenOptions {
                verify_data: round % 2 == 0,
            },
        ) {
            exercise(&t, &mut rng);
        }
    }
}

fn exercise(t: &Trace, rng: &mut Rng) {
    for s in 0..t.num_events() + 2 {
        let _ = t.event(s);
    }
    let mut buf = vec![0u8; 3 * PAGE_BYTES as usize];
    for _ in 0..50 {
        let addr = rng.below(0xc000);
        let len = rng.below(buf.len() as u64) as usize;
        let m = t.memory_at(rng.below(10));
        let _ = m.read(addr, &mut buf[..len]);
        let _ = m.view(addr, len);
    }
    let _ = t.verify_data();
    if let Some(g) = t.golden() {
        let _ = g.image(None);
    }
}

/// Arbitrary files with *valid* checksums (so the parser itself is exercised, not just the
/// checksum): open and reads never panic.
#[test]
fn arbitrary_files_with_valid_checksums_never_panic() {
    let mut rng = Rng(0xfeed_beef);
    let dir = tmp("arbitrary");
    for round in 0..400 {
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let names = [
            format::SEGMENTS_FILE,
            format::PAGES_IDX_FILE,
            format::DELTAS_IDX_FILE,
            format::PAGES_FILE,
            format::DELTAS_FILE,
            format::GOLDEN_FILE,
        ];
        let mut table = Vec::new();
        for n in names {
            let len = rng.below(if round % 4 == 0 { 9000 } else { 300 }) as usize;
            let mut b: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
            // Plausible magics half of the time, so parsing goes deeper.
            let magic: Option<&[u8; 8]> = match n {
                "segments" => Some(format::SEGMENTS_MAGIC),
                "pages.idx" => Some(format::PAGES_IDX_MAGIC),
                "deltas.idx" => Some(format::DELTAS_IDX_MAGIC),
                "golden" => Some(format::SECTION_MAGIC),
                _ => None,
            };
            if let Some(m) = magic
                && rng.below(2) == 0
                && b.len() >= 16
            {
                b[..8].copy_from_slice(m);
                b[8..12].copy_from_slice(&format::VERSION.to_le_bytes());
                if rng.below(2) == 0 {
                    let entry: u32 = if n == "segments" { 64 } else { 32 };
                    b[12..16].copy_from_slice(&entry.to_le_bytes());
                }
            }
            std::fs::write(dir.join(n), &b).unwrap();
            let hash = if n == "pages" || n == "deltas" {
                0
            } else {
                format::hash(&b)
            };
            table.push((n, b.len() as u64, hash));
        }
        let header = make_header(&mut rng, &table);
        std::fs::write(dir.join(format::HEADER_FILE), header).unwrap();
        if let Ok(t) = Trace::open_with(
            &dir,
            OpenOptions {
                verify_data: round % 2 == 0,
            },
        ) {
            exercise(&t, &mut rng);
        }
    }
    // Arbitrary header bytes alone.
    for _ in 0..2000 {
        let len = rng.below(400) as usize;
        let mut b: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
        if b.len() > 8 && rng.below(2) == 0 {
            b[..8].copy_from_slice(format::HEADER_MAGIC);
        }
        let _ = psvi_trace::Header::decode(&b);
    }
}

fn make_header(rng: &mut Rng, files: &[(&str, u64, u64)]) -> Vec<u8> {
    let mut h = Vec::new();
    h.extend_from_slice(format::HEADER_MAGIC);
    h.extend_from_slice(&format::VERSION.to_le_bytes());
    h.extend_from_slice(&0u32.to_le_bytes());
    h.extend_from_slice(&(PAGE_BYTES as u32).to_le_bytes());
    h.extend_from_slice(&0u32.to_le_bytes());
    for _ in 0..3 {
        h.extend_from_slice(&rng.below(40).to_le_bytes()); // event, page, delta counts
    }
    let frames = rng.below(3) as u32;
    h.extend_from_slice(&frames.to_le_bytes());
    h.extend_from_slice(&(files.len() as u32).to_le_bytes());
    h.extend_from_slice(&[0u8; 8]);
    for (n, size, hash) in files {
        let mut name = [0u8; 16];
        name[..n.len()].copy_from_slice(n.as_bytes());
        h.extend_from_slice(&name);
        h.extend_from_slice(&size.to_le_bytes());
        h.extend_from_slice(&hash.to_le_bytes());
    }
    for _ in 0..frames {
        let a = rng.below(40);
        h.extend_from_slice(&a.to_le_bytes());
        h.extend_from_slice(&(a + rng.below(5)).to_le_bytes());
        h.extend_from_slice(&[0u8; 8]);
    }
    h.extend_from_slice(&0u32.to_le_bytes());
    let total = (h.len() + 8) as u32;
    h[12..16].copy_from_slice(&total.to_le_bytes());
    let sum = format::hash(&h);
    h.extend_from_slice(&sum.to_le_bytes());
    h
}
