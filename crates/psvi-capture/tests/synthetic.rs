//! Tests against small synthetic captures written in KytyPS5's format (no real data needed).

use psvi_capture::synth::{SynthCall, SynthCapture, direct_range};
use psvi_capture::{
    Call, CallKind, Capture, FrameBoundary, IndexSource, MemError, OpenOptions, RangeInfo,
    RangeType,
};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn tmp(name: &str) -> PathBuf {
    let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("psvi-capture-tests")
        .join(name);
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn opts(cache: &std::path::Path) -> OpenOptions {
    OpenOptions {
        cache_dir: Some(cache.to_path_buf()),
        chunk_cache_bytes: 3 * 4096, // tiny: forces evictions
        blob_cache_bytes: 2 * 4096,
        threads: 3,
        ..Default::default()
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// A capture with two ranges, small chunks, a zero chunk and three memory records.
fn basic() -> SynthCapture {
    let mut s = SynthCapture {
        chunk_bytes: 8192,
        frames: 2,
        ..Default::default()
    };
    let a: Vec<u8> = (0..40960u32).map(|i| (i % 251) as u8).collect();
    let mut b = vec![0u8; 3 * 8192];
    b[8192 * 2 + 5] = 0x77; // chunks 0 and 1 of range b are zero
    s.add_range(direct_range(0x1_0000_0000, 40960, 0x10_0000), a);
    s.add_range(
        RangeInfo {
            start: 0x2_0000_0000,
            size: 3 * 8192,
            offset: 0,
            protection: 0x3,
            memory_type: 0,
            kind: RangeType::Flexible,
        },
        b,
    );
    s.push(SynthCall::Shader([0x2_0000_1000, 1, 0, 0, 0, 256, 0]));
    s.push(SynthCall::Start(10));
    s.push(SynthCall::Memory(vec![(0x1_0000_1000, vec![0xAA; 4096])])); // 2
    s.push(SynthCall::SuspendPoint); // 3
    s.push(SynthCall::Submit {
        queue: 0,
        address: 0x1_0000_0000,
        dwords: 16,
    }); // 4
    s.push(SynthCall::Memory(vec![
        (0x1_0000_1010, vec![0xBB; 16]),  // partial page
        (0x2_0000_0000, vec![0xCC; 100]), // into the zero chunk
    ])); // 5
    s.push(SynthCall::ReleaseRewind(0x1_0000_0040)); // 6
    s.push(SynthCall::SuspendPoint); // 7
    s.push(SynthCall::Memory(vec![(0x1_0000_1000, vec![0xDD; 8])])); // 8
    s.push(SynthCall::FrameEnd(11)); // 9
    s.push(SynthCall::VideoOut {
        kind: 8,
        args: vec![1, 2],
        blob: vec![1, 2, 3],
    }); // 10
    s.push(SynthCall::End); // 11
    s
}

#[test]
fn opens_and_reads_records() {
    let dir = tmp("basic");
    let cache = dir.join("cache");
    basic().write(&dir.join("cap")).unwrap();
    let cap = Capture::open_with(dir.join("cap"), &opts(&cache)).unwrap();
    assert_eq!(cap.header().version, 2);
    assert_eq!(cap.ranges().len(), 2);
    assert_eq!(cap.num_calls(), 12);
    assert_eq!(cap.snapshot_chunks(), (5 + 3, 2));
    assert_eq!(cap.open_report().source, IndexSource::Built);
    assert_eq!(cap.frame_boundary(), FrameBoundary::SuspendPoint);
    assert_eq!(cap.frames().len(), 2);
    assert_eq!(
        (cap.frames()[0].first_call, cap.frames()[0].end_call),
        (3, 7)
    );
    assert_eq!(
        (cap.frames()[1].first_call, cap.frames()[1].end_call),
        (7, 11)
    );

    let kinds: Vec<CallKind> = cap.calls().map(|c| c.unwrap().kind()).collect();
    assert_eq!(kinds[4], CallKind::Submit);
    match cap.call(4).unwrap().call() {
        Call::Submit {
            queue,
            address,
            dwords,
        } => {
            assert_eq!((queue, address, dwords), (0, 0x1_0000_0000, 16))
        }
        c => panic!("{c:?}"),
    }
    assert_eq!(cap.call(4).unwrap().waits().count(), 1);
    match cap.call(6).unwrap().call() {
        Call::ReleaseRewind { rewind } => assert_eq!(rewind, 0x1_0000_0040),
        c => panic!("{c:?}"),
    }
    match cap.call(0).unwrap().call() {
        Call::Shader(s) => assert_eq!(
            (s.address, s.shader_type, s.code_size_bytes, s.code_hash),
            (0x2_0000_1000, 1, 256, None),
            "a capture without the 8th argument has no registration hash"
        ),
        c => panic!("{c:?}"),
    }
    match cap.call(10).unwrap().call() {
        Call::VideoOut { kind, args } => {
            assert_eq!(kind, psvi_capture::VideoOutKind::SubmitFlip);
            assert_eq!(args.iter().collect::<Vec<_>>(), vec![1, 2]);
        }
        c => panic!("{c:?}"),
    }
    assert_eq!(cap.call(10).unwrap().blob().unwrap(), vec![1, 2, 3]);
    assert_eq!(cap.call(5).unwrap().memory_pages().unwrap(), (2, 116));
    assert_eq!(cap.delta_stats().1, 4096 + 116 + 8);
}

#[test]
fn guest_memory_versions() {
    let dir = tmp("versions");
    let cache = dir.join("cache");
    basic().write(&dir.join("cap")).unwrap();
    let cap = Capture::open_with(dir.join("cap"), &opts(&cache)).unwrap();
    let base = |i: u64| ((i % 40960) % 251) as u8;

    // Snapshot, across chunk borders (8 KiB chunks).
    let mut buf = vec![0u8; 20000];
    cap.snapshot_memory()
        .read(0x1_0000_0000 + 100, &mut buf)
        .unwrap();
    assert!(
        buf.iter()
            .enumerate()
            .all(|(i, b)| *b == base(100 + i as u64))
    );
    // Zero chunks read as zero; the stored chunk after them is intact.
    assert_eq!(cap.snapshot_memory().read_u32(0x2_0000_0000).unwrap(), 0);
    assert_eq!(
        cap.snapshot_memory().read_u32(0x2_0000_4004).unwrap(),
        0x0000_7700
    );
    // Unmapped.
    assert_eq!(
        cap.snapshot_memory().read_u32(0x1_0000_a000).unwrap_err(),
        MemError::Unmapped {
            addr: 0x1_0000_a000
        }
    );
    assert!(cap.snapshot_memory().read_u32(0x1_0000_9ffe).is_err());

    let page = 0x1_0000_1000u64;
    let at = |call: u32, off: u64| {
        cap.memory_at(call)
            .read_u32(page + off)
            .unwrap()
            .to_le_bytes()
    };
    // Before the first record: snapshot.
    assert_eq!(at(1, 0)[0], base(4096));
    // Record 2 writes the full page.
    assert_eq!(at(2, 0), [0xAA; 4]);
    assert_eq!(at(4, 0x10), [0xAA; 4]);
    // Record 5 writes 16 bytes inside it; the rest stays from record 2.
    assert_eq!(at(5, 0x10), [0xBB; 4]);
    assert_eq!(at(5, 0x0c), [0xAA; 4]);
    assert_eq!(at(5, 0x20), [0xAA; 4]);
    // Record 8 writes 8 bytes at the start.
    assert_eq!(at(8, 0), [0xDD; 4]);
    assert_eq!(at(8, 4), [0xDD; 4]);
    assert_eq!(at(8, 8), [0xAA; 4]);
    assert_eq!(at(8, 0x10), [0xBB; 4]);
    // A read spanning the written page and its neighbours.
    let mut b = vec![0u8; 3 * 4096];
    cap.memory_at(8).read(page - 4096, &mut b).unwrap();
    assert_eq!(b[4095], base(4095));
    assert_eq!(&b[4096..4104], &[0xDD; 8]);
    assert_eq!(&b[4104..4112], &[0xAA; 8]);
    assert_eq!(&b[4112..4128], &[0xBB; 16]);
    assert_eq!(b[8191], 0xAA);
    assert_eq!(b[8192], base(8192));
    // Writes into a zero chunk.
    assert_eq!(cap.memory_at(4).read_u32(0x2_0000_0000).unwrap(), 0);
    assert_eq!(
        cap.memory_at(5).read_u32(0x2_0000_0060).unwrap(),
        0xCCCC_CCCC
    );
    assert_eq!(cap.memory_at(5).read_u32(0x2_0000_0064).unwrap(), 0);
    assert!(cap.memory_at(5).page_written(0x2_0000_0fff));
    assert!(!cap.memory_at(4).page_written(0x2_0000_0000));
    let stats = cap.cache_stats();
    assert!(stats.chunk_resident <= 3 * 8192 + 8192);
}

#[test]
fn physical_aliases_see_writes() {
    let dir = tmp("alias");
    let mut s = SynthCapture {
        chunk_bytes: 4096,
        ..Default::default()
    };
    // Two views of the same physical memory, and an unrelated one.
    s.add_range(direct_range(0x10_0000_0000, 8192, 0x4000), vec![1; 8192]);
    s.add_range(
        RangeInfo {
            protection: 0x30,
            ..direct_range(0x20_0000_0000, 8192, 0x4000)
        },
        vec![1; 8192],
    );
    s.add_range(direct_range(0x30_0000_0000, 8192, 0x8000), vec![2; 8192]);
    s.push(SynthCall::Memory(vec![(0x10_0000_1000, vec![9; 4096])]));
    s.push(SynthCall::End);
    s.write(&dir.join("cap")).unwrap();
    let cap = Capture::open_with(dir.join("cap"), &opts(&dir.join("cache"))).unwrap();
    let m = cap.memory_at(0);
    assert_eq!(m.read_u32(0x10_0000_1000).unwrap(), 0x0909_0909);
    assert_eq!(m.read_u32(0x20_0000_1000).unwrap(), 0x0909_0909);
    assert_eq!(m.read_u32(0x20_0000_0000).unwrap(), 0x0101_0101);
    assert_eq!(m.read_u32(0x30_0000_1000).unwrap(), 0x0202_0202);
    assert_eq!(cap.delta_stats().2, 1);

    // Page keys: aliases share one physical key; the alias index maps it back to both.
    let k = cap.page_key(0x10_0000_1000);
    assert_eq!(k, psvi_capture::PHYS_TAG | 0x5000);
    assert_eq!(cap.page_key(0x20_0000_1000), k);
    assert_ne!(cap.page_key(0x30_0000_1000), k);
    assert_eq!(
        cap.page_key(0x40_0000_0000),
        0x40_0000_0000,
        "unmapped: guest address"
    );
    let idx = cap.alias_index();
    let mut g = Vec::new();
    idx.guests(k, &mut g);
    assert_eq!(g, vec![0x10_0000_1000, 0x20_0000_1000]);
    idx.guests(0x40_0000_0000, &mut g);
    assert_eq!(g, vec![0x40_0000_0000]);

    // The PM4 walker's memory trait reads the same bytes and reports the faulting address.
    use psvi_pm4::CommandMemory;
    let mut d = [0u32; 2];
    CommandMemory::read_dwords(&m, 0x20_0000_0ffc, &mut d).unwrap();
    assert_eq!(d, [0x0101_0101, 0x0909_0909]);
    let f = CommandMemory::read_dwords(&m, 0x30_0000_1ffc, &mut d).unwrap_err();
    assert_eq!(f.addr, 0x30_0000_2000);
}

#[test]
fn index_cache_round_trip_and_invalidation() {
    let dir = tmp("cache");
    let cache = dir.join("cache");
    basic().write(&dir.join("cap")).unwrap();
    let first = Capture::open_with(dir.join("cap"), &opts(&cache)).unwrap();
    assert_eq!(first.open_report().source, IndexSource::Built);
    assert!(first.open_report().cache_error.is_none());
    let path = first.open_report().index_path.clone().unwrap();
    assert!(path.starts_with(&cache));
    let second = Capture::open_with(dir.join("cap"), &opts(&cache)).unwrap();
    assert_eq!(second.open_report().source, IndexSource::Cache);
    assert_eq!(second.delta_stats(), first.delta_stats());
    assert_eq!(
        second.memory_at(8).read_u64(0x1_0000_1004).unwrap(),
        0xAAAA_AAAA_DDDD_DDDD
    );
    // A forced rebuild.
    let o = OpenOptions {
        rebuild_index: true,
        ..opts(&cache)
    };
    assert_eq!(
        Capture::open_with(dir.join("cap"), &o)
            .unwrap()
            .open_report()
            .source,
        IndexSource::Built
    );
    // A corrupt cache file is ignored and replaced.
    let mut bytes = std::fs::read(&path).unwrap();
    let n = bytes.len();
    bytes[n / 2] ^= 0x55;
    std::fs::write(&path, &bytes).unwrap();
    assert_eq!(
        Capture::open_with(dir.join("cap"), &opts(&cache))
            .unwrap()
            .open_report()
            .source,
        IndexSource::Built
    );
    assert_eq!(
        Capture::open_with(dir.join("cap"), &opts(&cache))
            .unwrap()
            .open_report()
            .source,
        IndexSource::Cache
    );
    // A changed capture gets a new index. (Unmap the capture first: Windows cannot rewrite a
    // file while a mapping of it is open.)
    drop((first, second));
    let mut s = basic();
    s.push(SynthCall::End);
    s.write(&dir.join("cap")).unwrap();
    let changed = Capture::open_with(dir.join("cap"), &opts(&cache)).unwrap();
    assert_eq!(changed.open_report().source, IndexSource::Built);
    assert_eq!(changed.num_calls(), 13);
    // No cache at all.
    let o = OpenOptions {
        cache_dir: None,
        ..opts(&cache)
    };
    let c = Capture::open_with(dir.join("cap"), &o).unwrap();
    assert_eq!(c.open_report().source, IndexSource::Built);
    assert!(c.open_report().index_path.is_none());
}

#[test]
fn rejects_corrupt_files() {
    let dir = tmp("corrupt");
    basic().write(&dir.join("cap")).unwrap();
    let o = OpenOptions {
        cache_dir: None,
        ..Default::default()
    };
    let calls = std::fs::read(dir.join("cap/calls.bin")).unwrap();
    std::fs::write(dir.join("cap/calls.bin"), &calls[..calls.len() - 3]).unwrap();
    assert!(Capture::open_with(dir.join("cap"), &o).is_err());
    std::fs::write(dir.join("cap/calls.bin"), &calls).unwrap();
    let snap = std::fs::read(dir.join("cap/snapshot.bin")).unwrap();
    std::fs::write(dir.join("cap/snapshot.bin"), &snap[..snap.len() - 1]).unwrap();
    assert!(Capture::open_with(dir.join("cap"), &o).is_err());
    std::fs::write(dir.join("cap/snapshot.bin"), &snap).unwrap();
    std::fs::write(dir.join("cap/header.json"), "{\"magic\":\"x\"}").unwrap();
    assert!(Capture::open_with(dir.join("cap"), &o).is_err());
}

/// Random writes against a reference model, read back from several threads at every call.
#[test]
fn random_deltas_match_reference_model_multithreaded() {
    let dir = tmp("random");
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut s = SynthCapture {
        chunk_bytes: 16384,
        ..Default::default()
    };
    let size = 64 * 4096u64;
    let starts = [0x40_0000_0000u64, 0x50_0000_0000];
    let mut model: BTreeMap<u64, u8> = BTreeMap::new();
    for (n, &st) in starts.iter().enumerate() {
        let data: Vec<u8> = (0..size)
            .map(|i| {
                if (i / 16384) % 3 == 1 {
                    0
                } else {
                    (i as u8) ^ (n as u8 * 31)
                }
            })
            .collect();
        for (i, b) in data.iter().enumerate() {
            model.insert(st + i as u64, *b);
        }
        s.add_range(direct_range(st, size, n as u64 * size), data);
    }
    // Snapshots of the model after each call.
    let mut versions: Vec<BTreeMap<u64, u8>> = Vec::new();
    for c in 0..40 {
        if c % 3 == 0 {
            s.push(SynthCall::Submit {
                queue: 0,
                address: starts[0],
                dwords: 4,
            });
        } else {
            let mut pages = Vec::new();
            for _ in 0..1 + rng.below(6) {
                let st = starts[rng.below(2) as usize];
                let page = st + rng.below(64) * 4096;
                let off = if rng.below(3) == 0 {
                    rng.below(4000)
                } else {
                    0
                };
                let len = if off == 0 && rng.below(2) == 0 {
                    4096
                } else {
                    1 + rng.below(4096 - off)
                };
                let v = rng.next() as u8;
                let bytes: Vec<u8> = (0..len).map(|i| v.wrapping_add(i as u8)).collect();
                for (i, b) in bytes.iter().enumerate() {
                    model.insert(page + off + i as u64, *b);
                }
                pages.push((page + off, bytes));
            }
            s.push(SynthCall::Memory(pages));
        }
        versions.push(model.clone());
    }
    s.write(&dir.join("cap")).unwrap();
    let cap = Capture::open_with(dir.join("cap"), &opts(&dir.join("cache"))).unwrap();
    std::thread::scope(|scope| {
        for t in 0..4u64 {
            let cap = &cap;
            let versions = &versions;
            scope.spawn(move || {
                let mut rng = Rng(0x1234_5678 + t);
                for _ in 0..300 {
                    let call = rng.below(versions.len() as u64) as u32;
                    let st = starts[rng.below(2) as usize];
                    let addr = st + rng.below(size - 9000);
                    let len = 1 + rng.below(9000) as usize;
                    let mut got = vec![0u8; len];
                    cap.memory_at(call).read(addr, &mut got).unwrap();
                    let want: Vec<u8> = (0..len as u64)
                        .map(|i| versions[call as usize][&(addr + i)])
                        .collect();
                    assert_eq!(got, want, "call {call} addr {addr:#x} len {len}");
                }
            });
        }
    });
}

/// Issue 123: a Shader call with an 8th argument carries the registration-time code hash.
#[test]
fn shader_calls_carry_the_registration_hash() {
    let dir = tmp("shader-hash");
    let cache = dir.join("cache");
    let mut s = basic();
    let hash = 0x9ccc_0a7a_e820_9510u64;
    s.calls.insert(1, SynthCall::ShaderHashed([0x2_0000_2000, 0, 0, 0, 0, 400, 0, hash as i64]));
    s.write(&dir.join("cap")).unwrap();
    let cap = Capture::open_with(dir.join("cap"), &opts(&cache)).unwrap();
    let shaders: Vec<_> = cap
        .calls()
        .filter_map(|c| match c.unwrap().call() {
            Call::Shader(m) => Some((m.address, m.code_size_bytes, m.code_hash)),
            _ => None,
        })
        .collect();
    assert_eq!(
        shaders,
        vec![(0x2_0000_1000, 256, None), (0x2_0000_2000, 400, Some(hash))]
    );
}
