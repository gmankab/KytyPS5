//! Checks against real KytyPS5 captures, referenced by path only (never copied).
//! `PSVI_CAPTURE=<dir>[:<dir>...]` selects the captures (a path list, `;` on Windows).
//! Skipped with a message when it is unset or names no capture directory.

use psvi_capture::format::iter_pages;
use psvi_capture::{Call, CallKind, Capture};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn captures() -> Vec<PathBuf> {
    let found: Vec<PathBuf> = std::env::var_os("PSVI_CAPTURE")
        .map(|v| std::env::split_paths(&v).collect::<Vec<_>>())
        .unwrap_or_default()
        .into_iter()
        .filter(|p| p.join("header.json").exists())
        .collect();
    if found.is_empty() {
        eprintln!("skipped: no real capture (set PSVI_CAPTURE=<capture dir>)");
    }
    found
}

#[test]
fn real_capture_structure() {
    for dir in captures() {
        let cap = Capture::open(&dir).unwrap();
        let h = cap.header().clone();
        assert_eq!(u64::from(cap.num_calls()), h.calls, "{}", dir.display());
        assert_eq!(cap.ranges().len() as u64, h.ranges);
        assert_eq!(cap.snapshot_file_bytes(), h.snapshot_bytes);
        assert_eq!(
            cap.calls_file_bytes(),
            h.call_bytes + {
                // call_bytes counts headers and packed blobs, not args and waits.
                cap.calls()
                    .map(|c| {
                        let c = c.unwrap();
                        u64::from(c.header.arg_count) * 8 + u64::from(c.header.wait_count) * 16
                    })
                    .sum::<u64>()
            }
        );
        assert_eq!(cap.snapshot_guest_bytes(), h.guest_bytes);
        assert_eq!(cap.frames().len() as u64, h.frames);
        let mut kinds: BTreeMap<CallKind, u32> = BTreeMap::new();
        for c in cap.calls() {
            let c = c.unwrap();
            *kinds.entry(c.kind()).or_default() += 1;
            if let Call::Other { kind, .. } = c.call() {
                panic!("unexpected record {kind:?} at {}", c.index);
            }
        }
        assert_eq!(kinds.get(&CallKind::Start), Some(&1));
        assert_eq!(kinds.get(&CallKind::End), Some(&1));
        assert!(kinds.get(&CallKind::Submit).copied().unwrap_or(0) >= 1);
        eprintln!("{}: {kinds:?}", dir.display());
    }
}

#[test]
fn real_capture_memory_records_read_back() {
    for dir in captures() {
        let cap = Capture::open(&dir).unwrap();
        let memory: Vec<u32> = (0..cap.num_calls())
            .filter(|&i| cap.call_kind(i) == Some(CallKind::Memory))
            .collect();
        // A few records spread over the capture: every page they wrote reads back at that call.
        let picks: Vec<u32> = (0..6).map(|k| memory[k * (memory.len() - 1) / 5]).collect();
        std::thread::scope(|s| {
            for &call in &picks {
                let cap = &cap;
                s.spawn(move || {
                    let rec = cap.call(call).unwrap();
                    let blob = rec.blob().unwrap();
                    let mem = cap.memory_at(call);
                    let mut checked = 0;
                    for p in iter_pages(&blob).take(64) {
                        let p = p.unwrap();
                        let mut got = vec![0u8; p.data.len()];
                        mem.read(p.address, &mut got).unwrap();
                        assert_eq!(got, p.data, "call {call} page {:#x}", p.address);
                        checked += 1;
                    }
                    assert!(checked > 0);
                });
            }
        });
        // Submitted command buffers are readable at their call.
        for i in 0..cap.num_calls() {
            if let Call::Submit {
                address, dwords, ..
            } = cap.call(i).unwrap().call()
            {
                let mut buf = vec![0u32; dwords.min(4096) as usize];
                cap.memory_at(i).read_dwords(address, &mut buf).unwrap();
                assert_eq!(
                    buf[0] >> 30,
                    3,
                    "submit at call {i} does not start with a type-3 packet"
                );
            }
        }
    }
}
