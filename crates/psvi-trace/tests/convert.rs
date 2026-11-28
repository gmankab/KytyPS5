//! Converter: on a synthetic capture (always) and on real captures (`PSVI_CAPTURE`), the
//! trace's memory as of every event equals the capture's memory at that event's call, for
//! every page the trace holds; events, ranges and frames are right; add-pages extends.

use psvi_capture::Capture;
use psvi_trace::convert::{self, ConvertOptions, PageMode, flags};
use psvi_trace::format::{PAGE_BYTES, kind};
use psvi_trace::testing::{self, write_synth_capture};
use psvi_trace::{OpenOptions, Trace};
use std::path::PathBuf;

fn tmp(name: &str) -> PathBuf {
    let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("psvi-trace-convert")
        .join(name);
    let _ = std::fs::remove_dir_all(&p);
    p
}

fn open_capture(dir: &std::path::Path) -> Capture {
    Capture::open_with(
        dir,
        &psvi_capture::OpenOptions {
            cache_dir: None,
            ..Default::default()
        },
    )
    .unwrap()
}

/// Memory equivalence at every event (or every `stride`-th) for every trace page.
fn assert_equivalent(cap: &Capture, t: &Trace, stride: u64) {
    let pages: Vec<u64> = (0..t.num_pages())
        .map(|i| t.page_entry(i).unwrap().addr)
        .collect();
    let mut buf = vec![0u8; PAGE_BYTES as usize];
    let mut checked = 0u64;
    for seq in (0..t.num_events()).step_by(stride as usize) {
        let e = t.event(seq).unwrap();
        let cm = cap.memory_at(e.source);
        let tm = t.memory_at(seq);
        for &p in &pages {
            let got = tm.page(p).unwrap();
            match cm.read(p, &mut buf) {
                Ok(()) => assert_eq!(
                    got,
                    &buf[..],
                    "page {p:#x} at event {seq} (call {})",
                    e.source
                ),
                Err(_) => assert!(
                    got.iter().all(|&b| b == 0),
                    "unmapped page {p:#x} must read as zero"
                ),
            }
            checked += 1;
        }
    }
    assert!(checked > 0);
}

#[test]
fn synthetic_walked_and_all_nonzero() {
    let cdir = tmp("capture");
    let layout = write_synth_capture(&cdir).unwrap();
    let cap = open_capture(&cdir);
    for mode in [PageMode::Walked, PageMode::AllNonzero] {
        let out = tmp(if mode == PageMode::Walked {
            "walked"
        } else {
            "all"
        });
        let rep = convert::convert(
            &cap,
            &out,
            &ConvertOptions {
                pages: mode,
                threads: 3,
                golden: true,
            },
        )
        .unwrap();
        assert_eq!(rep.orphan_releases, 0);
        assert_eq!(rep.incomplete_walks, 0);
        assert_eq!(rep.walked_events, 3);
        let t = Trace::open_with(&out, OpenOptions { verify_data: true }).unwrap();
        assert_equivalent(&cap, &t, 1);
        // Events: one per non-memory call, sources increasing.
        let kinds: Vec<u16> = t.events().map(|e| e.kind).collect();
        assert_eq!(
            kinds,
            [
                kind::START,
                kind::SHADER,
                kind::SUSPEND_POINT,
                kind::SUBMIT,
                kind::RELEASE,
                kind::SUSPEND_POINT,
                kind::RELEASE,
                kind::FLIP,
                kind::END
            ]
        );
        let rel: Vec<_> = t.events().filter(|e| e.kind == kind::RELEASE).collect();
        assert_eq!(rel[0].addr, layout.rewind1);
        assert_eq!(rel[1].addr, layout.rewind2);
        for r in &rel {
            assert_ne!(r.flags & flags::RANGE_KNOWN, 0);
            assert!(r.dwords >= 2);
        }
        assert_eq!(
            rel[0].aux,
            testing::A + 0x5000,
            "jump target after the first rewind"
        );
        let f = t.frames();
        assert_eq!(f.len(), 2);
        assert_eq!(
            (f[0].first_seq, f[0].end_seq, f[1].first_seq, f[1].end_seq),
            (2, 5, 5, 8)
        );
        // Walked pages: DCB, stub, seg3, seg2 (written via the alias), the register table.
        for p in [
            testing::A,
            testing::A + 0x1000,
            testing::A + 0x2000,
            testing::A + 0x5000,
            layout.table & !0xfff,
        ] {
            assert!(t.find_page(p).is_some(), "page {p:#x}");
        }
        match mode {
            PageMode::Walked => {
                assert!(t.find_page(testing::A + 0x3000).is_none());
                assert_eq!(t.num_pages(), 5);
            }
            PageMode::AllNonzero => {
                assert!(t.find_page(testing::A + 0x3000).is_some());
                // The alias of the segment page is in the trace and sees the same bytes.
                assert!(t.find_page(testing::B + 0x1000).is_some());
                let s = t.num_events() - 1;
                assert_eq!(
                    t.memory_at(s).page(testing::B + 0x1000).unwrap(),
                    t.memory_at(s).page(testing::A + 0x5000).unwrap()
                );
            }
        }
    }
}

#[test]
fn add_pages_extends_a_walked_trace() {
    let cdir = tmp("capture-add");
    write_synth_capture(&cdir).unwrap();
    let cap = open_capture(&cdir);
    let out = tmp("walked-add");
    convert::convert(
        &cap,
        &out,
        &ConvertOptions {
            pages: PageMode::Walked,
            threads: 1,
            golden: false,
        },
    )
    .unwrap();
    let list = format!(
        "# misses\n{:#x}\n{}\n{:#x}\n",
        testing::A + 0x3004,
        testing::A,
        testing::B + 0x1000
    );
    let pages = convert::parse_page_list(&list).unwrap();
    let r = convert::add_pages(&cap, &out, &pages).unwrap();
    assert_eq!((r.added, r.already_present), (2, 1));
    assert!(
        r.deltas >= 2,
        "A+0x3000 and the alias page change during the capture"
    );
    let t = Trace::open_with(&out, OpenOptions { verify_data: true }).unwrap();
    assert_eq!(t.num_pages(), 7);
    assert_equivalent(&cap, &t, 1);
    assert!(convert::parse_page_list("zzz").is_err());
}

#[test]
fn convert_refuses_existing_output() {
    let cdir = tmp("capture-refuse");
    write_synth_capture(&cdir).unwrap();
    let cap = open_capture(&cdir);
    let out = tmp("refuse");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("x"), b"x").unwrap();
    assert!(convert::convert(&cap, &out, &ConvertOptions::default()).is_err());
}

/// `PSVI_CAPTURE=<dir>[:<dir>...]`; output under `PSVI_TRACE_SCRATCH` (default: this crate's
/// test temp dir). Walked mode only (seconds, tens of MB).
#[test]
fn real_captures_walked_equivalence() {
    let caps: Vec<PathBuf> = std::env::var_os("PSVI_CAPTURE")
        .map(|v| {
            std::env::split_paths(&v)
                .filter(|p| p.join("header.json").exists())
                .collect()
        })
        .unwrap_or_default();
    if caps.is_empty() {
        eprintln!("skipped: no real capture (set PSVI_CAPTURE=<capture dir>)");
        return;
    }
    let scratch = std::env::var_os("PSVI_TRACE_SCRATCH")
        .map(PathBuf::from)
        .unwrap_or_else(|| tmp("real"));
    for (i, c) in caps.iter().enumerate() {
        let cap = Capture::open(c).unwrap();
        let out = scratch.join(format!("real-walked-{i}"));
        let _ = std::fs::remove_dir_all(&out);
        let rep = convert::convert(
            &cap,
            &out,
            &ConvertOptions {
                pages: PageMode::Walked,
                golden: false,
                ..Default::default()
            },
        )
        .unwrap();
        eprintln!("capture {i}: {rep:?}");
        assert_eq!(rep.orphan_releases, 0);
        assert_eq!(rep.incomplete_walks, 0);
        let t = Trace::open_with(&out, OpenOptions { verify_data: true }).unwrap();
        // Every walked event, every page: bit-identical to the capture's view.
        let pages: Vec<u64> = (0..t.num_pages())
            .map(|k| t.page_entry(k).unwrap().addr)
            .collect();
        let mut buf = vec![0u8; PAGE_BYTES as usize];
        for e in t.events().filter(|e| e.flags & flags::RANGE_KNOWN != 0) {
            let cm = cap.memory_at(e.source);
            let tm = t.memory_at(e.seq);
            for &p in &pages {
                if cm.read(p, &mut buf).is_ok() {
                    assert_eq!(tm.page(p).unwrap(), &buf[..], "page {p:#x} event {}", e.seq);
                }
            }
        }
        let _ = std::fs::remove_dir_all(&out);
    }
}

/// An existing all-nonzero trace (`PSVI_TRACE_ALL=<trace dir>`) of the first `PSVI_CAPTURE`:
/// a deterministic sample of pages at a few events equals the capture's memory.
#[test]
fn real_all_nonzero_trace_sampled_equivalence() {
    let (Some(tdir), Some(cdir)) = (
        std::env::var_os("PSVI_TRACE_ALL").map(PathBuf::from),
        std::env::var_os("PSVI_CAPTURE").and_then(|v| std::env::split_paths(&v).next()),
    ) else {
        eprintln!("skipped: set PSVI_TRACE_ALL=<all-nonzero trace> and PSVI_CAPTURE=<its capture>");
        return;
    };
    let cap = Capture::open(&cdir).unwrap();
    let t = Trace::open(&tdir).unwrap();
    let n = t.num_pages();
    let mut buf = vec![0u8; PAGE_BYTES as usize];
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let events: Vec<u64> = (0..6).map(|k| k * (t.num_events() - 1) / 5).collect();
    let mut checked = 0;
    for &seq in &events {
        let e = t.event(seq).unwrap();
        let (cm, tm) = (cap.memory_at(e.source), t.memory_at(seq));
        for _ in 0..3000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let p = t.page_entry(x % n).unwrap().addr;
            if cm.read(p, &mut buf).is_ok() {
                assert_eq!(tm.page(p).unwrap(), &buf[..], "page {p:#x} event {seq}");
                checked += 1;
            }
        }
    }
    eprintln!("checked {checked} pages");
    assert!(checked > 10_000);
}
