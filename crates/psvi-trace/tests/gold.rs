//! Gold sections (gpu-state images, golden passes): round trip from the reference emulator's
//! golden format, deduplication, lookup, robustness, and (env-gated) equality with what the
//! reference Python reader exports for the real golden capture set.
//!
//! Real data: `PSVI_GOLD_CAPTURE=<capture dir>` and `PSVI_GOLD_DUMP=<path to gold_dump.py>`;
//! optional `PSVI_GOLD_TRACE=<trace converted from it>` (else the test converts into a
//! temporary directory, ~6 GB, and removes it).

use psvi_trace::gold_convert::{GoldOptions, add_gold};
use psvi_trace::testing::{SynthGold, write_synth_gold};
use psvi_trace::{
    Aspect, DataStatus, EventRecord, FrameEntry, ImageQuery, PassKind, Role, Trace, TraceWriter,
};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

fn tmp(name: &str) -> PathBuf {
    let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("psvi-trace-gold")
        .join(name);
    let _ = std::fs::remove_dir_all(&p);
    p
}

/// A minimal trace with the gold data of `src`.
fn trace_with_gold(src: &Path, out: &Path) -> psvi_trace::gold_convert::GoldReport {
    let mut w = TraceWriter::create(out).unwrap();
    w.add_page(0x1000, &[1u8; 4096]).unwrap();
    w.add_event(EventRecord {
        kind: 1,
        ..Default::default()
    });
    w.add_frame(FrameEntry {
        first_seq: 0,
        end_seq: 1,
        source_index: 0,
        flags: 0,
    });
    let rep = add_gold(src, &mut w, &GoldOptions { threads: 3 }).unwrap();
    w.finish().unwrap();
    rep
}

fn synth(name: &str) -> (PathBuf, SynthGold, Trace) {
    let base = tmp(name);
    let sg = write_synth_gold(&base.join("cap")).unwrap();
    trace_with_gold(&base.join("cap"), &base.join("trace"));
    let t = Trace::open(base.join("trace")).unwrap();
    (base, sg, t)
}

#[test]
fn synthetic_round_trip() {
    let (_base, sg, t) = synth("round_trip");
    let g = t.gold();
    // Not-selected images are not stored.
    assert_eq!(g.gpu_images().len(), sg.images.len());
    for ((id, addr, subs), img) in sg.images.iter().zip(g.gpu_images()) {
        assert_eq!(img.source_id, *id);
        assert_eq!(img.key.address, *addr);
        let stored: Vec<&[u8]> = img
            .subresources
            .iter()
            .filter_map(|s| t.gpu_state_bytes(&s.data))
            .collect();
        assert_eq!(stored.len(), subs.len());
        for (a, b) in stored.iter().zip(subs) {
            assert_eq!(*a, b.as_slice());
        }
    }
    // Mips and the MSAA subresource.
    let d = &g.gpu_images()[1];
    assert_eq!(d.subresources.len(), 2);
    assert_eq!(d.subresource(Aspect::Depth, 1, 0).unwrap().layout.width, 16);
    assert!(d.subresource(Aspect::Color, 0, 0).is_none());
    let m = &g.gpu_images()[3];
    assert_eq!(m.subresources[0].status, DataStatus::Msaa);
    assert!(!m.subresources[0].data.is_some());
    // Identical bytes stored once.
    assert_eq!(
        g.gpu_images()[0].subresources[0].data.offset,
        g.gpu_images()[2].subresources[0].data.offset
    );
    // Passes, targets, final frame.
    assert_eq!(g.passes().len(), sg.passes.len());
    for ((n, first, last, targets), p) in sg.passes.iter().zip(g.passes()) {
        assert_eq!((p.pass, p.first_op, p.last_op), (*n, *first, *last));
        assert_eq!(p.targets.len(), targets.len());
        for (want, have) in targets.iter().zip(&p.targets) {
            assert_eq!(want.as_deref(), t.golden_bytes(&have.data));
        }
    }
    let p1 = &g.passes()[1];
    assert_eq!(p1.ops(), 3..10);
    assert_eq!(
        p1.targets.iter().map(|x| x.role).collect::<Vec<_>>(),
        [Role::Color, Role::Depth, Role::Stencil]
    );
    assert_eq!(p1.targets[1].format, 130);
    let p2 = &g.passes()[2];
    assert!(p2.targets[0].dedup);
    assert_eq!(p2.targets[0].data, p1.targets[0].data);
    assert_eq!(p2.targets[1].status, DataStatus::Lost);
    assert_eq!(p2.targets[1].format, 0);
    let (fp, ft) = g.final_target().unwrap();
    assert_eq!(
        (fp.pass, fp.kind, ft.role),
        (3, PassKind::Flip, Role::Display)
    );
    assert_eq!(g.passes()[3].op_count(), 0);
    assert_eq!(g.pass_of_op(5).unwrap().pass, 1);
    assert!(g.pass_of_op(99).is_none());
    // GPU-written buffer ranges.
    assert_eq!(
        g.gpu_buffer_ranges(),
        &[(0x800_0000, 0x800_2000), (0x900_0000, 0x900_1000)]
    );
    assert!(g.overlaps_gpu_buffer(0x800_1ff0, 0x100));
    assert!(g.overlaps_gpu_buffer(0x7ff_ff00, 0x101));
    assert!(!g.overlaps_gpu_buffer(0x7ff_ff00, 0x100));
    assert!(!g.overlaps_gpu_buffer(0x800_2000, 0x100));
    // Everything hashes.
    t.verify_data().unwrap();
}

#[test]
fn lookup_by_address_and_fields() {
    let (_base, _sg, t) = synth("lookup");
    let g = t.gold();
    // 0x1000_4800 lies in image 0 (0x1000_0000 + 64 KiB) and image 4 (0x1000_4000 + 4 KiB).
    let all = g.lookup(0x1000_4800, &ImageQuery::default());
    assert_eq!(all.len(), 2);
    // Without constraints the closer start wins.
    assert_eq!(g.gpu_images()[all[0].index].source_id, 4);
    assert_eq!(all[0].offset, 0x800);
    let q = ImageQuery {
        width: Some(64),
        guest_format: Some(10),
        ..Default::default()
    };
    let m = g.lookup(0x1000_4800, &q);
    assert_eq!(g.gpu_images()[m[0].index].source_id, 0);
    assert!(m[0].mismatches.is_empty());
    assert_eq!(m[1].mismatches, ["guest_format", "width"]);
    assert!(g.lookup(0x0fff_ffff, &q).is_empty());
    assert!(g.lookup(0x1001_0000, &q).is_empty());
    assert_eq!(g.lookup(0x2000_7fff, &q).len(), 1);
}

#[test]
fn source_corruption_is_an_error() {
    let base = tmp("corrupt");
    write_synth_gold(&base.join("cap")).unwrap();
    // Flip one byte inside the first zstd frame of gpu-state/data.bin.
    let p = base.join("cap/gpu-state/data.bin");
    let mut b = std::fs::read(&p).unwrap();
    b[40] ^= 0x55;
    std::fs::write(&p, &b).unwrap();
    let mut w = TraceWriter::create(base.join("trace")).unwrap();
    assert!(add_gold(&base.join("cap"), &mut w, &GoldOptions { threads: 2 }).is_err());
}

#[test]
fn corrupt_trace_records_never_panic() {
    let (base, _sg, t) = synth("fuzz");
    drop(t);
    let dir = base.join("trace");
    let orig = std::fs::read(dir.join("golden")).unwrap();
    let hdr = std::fs::read(dir.join("trace.hdr")).unwrap();
    let mut x = 0x1234_5678_9abc_def1u64;
    for round in 0..300 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let mut b = orig.clone();
        // Corrupt inside the record table / payloads, then fix the header checksum so the
        // reader gets to the record decoding.
        let at = 32 + (x as usize % (b.len() - 32).min(64 * 1024));
        b[at] ^= (x >> 32) as u8 | 1;
        std::fs::write(dir.join("golden"), &b).unwrap();
        let mut h = psvi_trace::Header::decode(&hdr).unwrap();
        for f in &mut h.files {
            if f.name == "golden" {
                f.hash = 0;
            }
        }
        std::fs::write(dir.join("trace.hdr"), h.encode()).unwrap();
        // Either an error or a trace whose accessors stay in bounds.
        if let Ok(t) = Trace::open(&dir) {
            for p in t.gold().passes() {
                for tg in &p.targets {
                    let _ = t.golden_bytes(&tg.data);
                }
            }
            let _ = t.verify_gold_data();
        }
        let _ = round;
    }
    std::fs::write(dir.join("golden"), &orig).unwrap();
    std::fs::write(dir.join("trace.hdr"), &hdr).unwrap();
    Trace::open(&dir).unwrap().verify_data().unwrap();
}

#[test]
fn newer_record_version_is_a_clear_error() {
    let (base, _sg, t) = synth("version");
    drop(t);
    let dir = base.join("trace");
    let mut b = std::fs::read(dir.join("gpu-state")).unwrap();
    // First record's payload offset (record table at 32, offset field at +24).
    let off = u64::from_le_bytes(b[32 + 24..32 + 32].try_into().unwrap()) as usize;
    b[off] = 2;
    std::fs::write(dir.join("gpu-state"), &b).unwrap();
    let hdr = std::fs::read(dir.join("trace.hdr")).unwrap();
    let mut h = psvi_trace::Header::decode(&hdr).unwrap();
    for f in &mut h.files {
        if f.name == "gpu-state" {
            f.hash = psvi_trace::format::hash(&b);
        }
    }
    std::fs::write(dir.join("trace.hdr"), h.encode()).unwrap();
    let e = Trace::open(&dir).unwrap_err().to_string();
    assert!(e.contains("payload version 2"), "{e}");
}

#[test]
fn traces_without_gold_still_read() {
    let base = tmp("plain");
    let mut w = TraceWriter::create(&base).unwrap();
    w.add_page(0x1000, &[3u8; 4096]).unwrap();
    w.finish().unwrap();
    let t = Trace::open(&base).unwrap();
    assert!(t.gold().is_empty());
    assert!(t.gold().final_target().is_none());
}

#[test]
fn add_pages_keeps_gold() {
    let (base, _sg, t) = synth("append");
    drop(t);
    let mut w = TraceWriter::append(base.join("trace")).unwrap();
    w.add_page(0x9000, &[9u8; 4096]).unwrap();
    w.finish().unwrap();
    let t = Trace::open(base.join("trace")).unwrap();
    assert_eq!(t.gold().gpu_images().len(), 4);
    t.verify_data().unwrap();
}

// ---------------------------------------------------------------------------------------------
// Against the reference reader.

fn sha(b: &[u8]) -> String {
    let d = Sha256::digest(b);
    d.iter().map(|x| format!("{x:02x}")).collect()
}

/// Runs the Python export and compares every line with the trace. Returns (blobs compared,
/// bytes).
fn compare_with_python(dump: &Path, capture: &Path, t: &Trace) -> (u64, u64) {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/support/gold_hashes.py");
    let out = Command::new("python3")
        .arg("-I")
        .arg(&script)
        .arg(dump)
        .arg(capture)
        .output()
        .expect("python3");
    assert!(
        out.status.success(),
        "gold_hashes.py failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    let g = t.gold();
    let by_id: HashMap<u32, usize> = g
        .gpu_images()
        .iter()
        .enumerate()
        .map(|(i, img)| (img.source_id, i))
        .collect();
    let by_pass: HashMap<u32, usize> = g
        .passes()
        .iter()
        .enumerate()
        .map(|(i, p)| (p.pass, i))
        .collect();
    let (mut images, mut passes, mut blobs, mut bytes) = (0, 0, 0u64, 0u64);
    let mut cache: HashMap<(u8, u64), String> = HashMap::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split(' ').collect();
        let n = |i: usize| f[i].parse::<u64>().unwrap();
        match f[0] {
            "I" => {
                let img = &g.gpu_images()[by_id[&(n(1) as u32)]];
                let k = &img.key;
                assert_eq!(
                    (k.address, k.size, k.width as u64, k.height as u64),
                    (n(2), n(3), n(4), n(5)),
                    "{line}"
                );
                assert_eq!(u64::from(img.backing.format), n(6), "{line}");
                assert_eq!(img.subresources.len() as u64, n(7), "{line}");
                images += 1;
            }
            "S" => {
                let img = &g.gpu_images()[by_id[&(n(1) as u32)]];
                let s = &img.subresources[n(2) as usize];
                let data = t.gpu_state_bytes(&s.data).expect("stored");
                assert_eq!(data.len() as u64, n(3), "{line}");
                let h = cache.entry((0, s.data.offset)).or_insert_with(|| sha(data));
                assert_eq!(h, f[4], "gpu-state image {} sub {}", f[1], f[2]);
                blobs += 1;
                bytes += data.len() as u64;
            }
            "P" => {
                let p = &g.passes()[by_pass[&(n(1) as u32)]];
                let kind = if f[2] == "flip" {
                    PassKind::Flip
                } else {
                    PassKind::Pass
                };
                assert_eq!(p.kind, kind, "{line}");
                assert_eq!(p.first_op, f[3].parse::<i64>().unwrap(), "{line}");
                assert_eq!(p.last_op, f[4].parse::<i64>().unwrap(), "{line}");
                assert_eq!(p.targets.len() as u64, n(5), "{line}");
                passes += 1;
            }
            "T" => {
                let p = &g.passes()[by_pass[&(n(1) as u32)]];
                let tg = &p.targets[n(2) as usize];
                let data = t.golden_bytes(&tg.data).expect("stored");
                assert_eq!(data.len() as u64, n(3), "{line}");
                let h = cache
                    .entry((1, tg.data.offset))
                    .or_insert_with(|| sha(data));
                assert_eq!(h, f[4], "pass {} target {}", f[1], f[2]);
                blobs += 1;
                bytes += data.len() as u64;
            }
            "F" => {
                let (p, _) = g.final_target().expect("final frame");
                assert_eq!(u64::from(p.pass), n(1));
            }
            _ => panic!("unexpected line {line}"),
        }
    }
    assert_eq!(images, g.gpu_images().len());
    assert_eq!(passes, g.passes().len());
    (blobs, bytes)
}

#[test]
fn synthetic_matches_reference_reader() {
    let Ok(dump) = std::env::var("PSVI_GOLD_DUMP") else {
        eprintln!("skipped: PSVI_GOLD_DUMP (path to gold_dump.py) not set");
        return;
    };
    let (base, _sg, t) = synth("python");
    let (blobs, _) = compare_with_python(Path::new(&dump), &base.join("cap"), &t);
    assert_eq!(blobs, 4 + 5);
}

#[test]
fn real_golden_set_matches_reference_reader() {
    let (Ok(cap), Ok(dump)) = (
        std::env::var("PSVI_GOLD_CAPTURE"),
        std::env::var("PSVI_GOLD_DUMP"),
    ) else {
        eprintln!(
            "skipped: set PSVI_GOLD_CAPTURE=<golden capture dir> and PSVI_GOLD_DUMP=<gold_dump.py> (optional PSVI_GOLD_TRACE=<converted trace>)"
        );
        return;
    };
    let cap = PathBuf::from(cap);
    let (dir, temp) = match std::env::var("PSVI_GOLD_TRACE") {
        Ok(t) => (PathBuf::from(t), false),
        Err(_) => {
            let d = tmp("real");
            let rep = trace_with_gold(&cap, &d);
            eprintln!("converted: {rep:?}");
            (d, true)
        }
    };
    let t = Trace::open(&dir).unwrap();
    let t0 = std::time::Instant::now();
    let (blobs, bytes) = compare_with_python(Path::new(&dump), &cap, &t);
    eprintln!(
        "{} images, {} passes, {blobs} blobs ({:.1} MiB) equal to the reference reader's export ({:.1} s)",
        t.gold().gpu_images().len(),
        t.gold().passes().len(),
        bytes as f64 / (1 << 20) as f64,
        t0.elapsed().as_secs_f64()
    );
    assert!(blobs > 0);
    drop(t);
    if temp {
        let _ = std::fs::remove_dir_all(&dir);
    }
}

fn pack_kglb(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&0x424C_474Bu32.to_le_bytes());
    let chunk_max = 4usize << 20;
    let chunks = raw.len().div_ceil(chunk_max);
    out.extend_from_slice(&(chunks as u32).to_le_bytes());
    out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
    for part in raw.chunks(chunk_max) {
        let packed = zstd::bulk::compress(part, 1).unwrap();
        out.extend_from_slice(&(part.len() as u32).to_le_bytes());
        out.extend_from_slice(&(packed.len() as u32).to_le_bytes());
        out.extend_from_slice(&packed);
    }
    out
}

#[test]
fn golden_pass_buffers_round_trip() {
    let base = tmp("pass_buffers");
    let cap = base.join("cap");
    let bdir = cap.join("golden").join("buffers");
    std::fs::create_dir_all(&bdir).unwrap();
    let d0: Vec<u8> = (0..1024u32).map(|i| (i * 7) as u8).collect();
    let d1: Vec<u8> = (0..64u32).map(|i| (i ^ 0x5A) as u8).collect();
    let mut data_bin = Vec::new();
    let off0 = data_bin.len() as u64;
    let b0 = pack_kglb(&d0);
    data_bin.extend_from_slice(&b0);
    let off1 = data_bin.len() as u64;
    let b1 = pack_kglb(&d1);
    data_bin.extend_from_slice(&b1);
    std::fs::write(bdir.join("data.bin"), &data_bin).unwrap();
    let h0 = psvi_trace::format::hash(&d0);
    let h1 = psvi_trace::format::hash(&d1);
    let jsonl = format!(
        "{{\"pass\":0,\"frame\":0,\"frame_pass\":0,\"first_op\":0,\"last_op\":5,\"end\":\"targets\",\"selected\":true,\"ranges\":[\
         {{\"address\":\"0x10000000\",\"size\":{},\"writer_ops\":[1,3],\"offset\":{},\"packed_bytes\":{},\"xxh3\":\"{:016x}\",\"dedup\":false,\"status\":\"ok\"}},\
         {{\"address\":\"0x20000000\",\"size\":4096,\"writer_ops\":[4],\"status\":\"cap\"}}]}}\n\
         {{\"pass\":1,\"frame\":0,\"frame_pass\":1,\"first_op\":6,\"last_op\":6,\"end\":\"targets\",\"selected\":true,\"ranges\":[]}}\n\
         {{\"pass\":2,\"frame\":0,\"frame_pass\":2,\"first_op\":7,\"last_op\":9,\"end\":\"suspend\",\"selected\":true,\"ranges\":[\
         {{\"address\":\"0x10000000\",\"size\":{},\"writer_ops\":[8],\"offset\":{},\"packed_bytes\":{},\"xxh3\":\"{:016x}\",\"dedup\":true,\"status\":\"ok\"}},\
         {{\"address\":\"0x30000000\",\"size\":{},\"writer_ops\":[],\"offset\":{},\"packed_bytes\":{},\"xxh3\":\"{:016x}\",\"dedup\":false,\"status\":\"ok\"}}]}}\n",
        d0.len(), off0, b0.len(), h0,
        d0.len(), off0, b0.len(), h0,
        d1.len(), off1, b1.len(), h1,
    );
    std::fs::write(bdir.join("passes.jsonl"), jsonl).unwrap();

    let rep = trace_with_gold(&cap, &base.join("trace"));
    assert_eq!(rep.buffer_passes, 3);
    assert_eq!(rep.buffer_ranges, 4);
    assert_eq!(rep.buffer_ranges_without_data, 1);

    let t = Trace::open(base.join("trace")).unwrap();
    let g = t.gold();
    assert_eq!(g.pass_buffers().len(), 3);
    let p0 = g.pass_buffers_for(0).unwrap();
    assert_eq!(p0.ranges.len(), 2);
    assert_eq!(p0.ranges[0].address, 0x1000_0000);
    assert_eq!(p0.ranges[0].writer_ops, vec![1, 3]);
    assert_eq!(t.golden_bytes(&p0.ranges[0].data), Some(d0.as_slice()));
    assert_eq!(p0.ranges[1].status, DataStatus::Cap);
    assert!(!p0.ranges[1].data.is_some());
    assert!(g.pass_buffers_for(1).unwrap().ranges.is_empty());
    let p2 = g.pass_buffers_for(2).unwrap();
    assert!(p2.ranges[0].dedup);
    assert_eq!(p2.ranges[0].data, p0.ranges[0].data);
    assert_eq!(t.golden_bytes(&p2.ranges[1].data), Some(d1.as_slice()));
    assert!(p2.ranges[1].writer_ops.is_empty());

    // Batched comparison: first range matches, second differs -> reports second with its writer_ops;
    // pass 0 skips the Cap range and counts a missing range in missing_in_arena.
    let mut bad_d1 = d1.clone();
    bad_d1[5] ^= 0xff;
    let rep2 = psvi_trace::gold::compare_pass_buffers_batched(
        2,
        p2,
        |ranges| {
            assert_eq!(ranges, &[(0x1000_0000, d0.len() as u64), (0x3000_0000, d1.len() as u64)]);
            vec![Some(d0.clone()), Some(bad_d1.clone())]
        },
        |d| t.golden_bytes(d),
    );
    assert_eq!(rep2.compared, 2);
    assert_eq!(rep2.matching, 1);
    assert_eq!(rep2.missing_in_arena, 0);
    let diff = rep2.first_diff.as_ref().unwrap();
    assert_eq!(diff.address, 0x3000_0000);
    assert_eq!(diff.first_offset, 5);
    assert_eq!(diff.got_byte, bad_d1[5]);
    assert_eq!(diff.want_byte, d1[5]);
    assert_eq!(diff.diff_bytes, 1);

    let rep0 = psvi_trace::gold::compare_pass_buffers_batched(
        0,
        p0,
        |ranges| {
            assert_eq!(ranges, &[(0x1000_0000, d0.len() as u64)]);
            vec![None]
        },
        |d| t.golden_bytes(d),
    );
    assert_eq!(rep0.total_ranges, 2);
    assert_eq!(rep0.compared, 0);
    assert_eq!(rep0.missing_in_arena, 1);
    assert!(rep0.first_diff.is_none());
}

#[test]
fn compare_records_classifies_append_lists() {
    use psvi_trace::gold::{RecordCompare, RecordRange, compare_records};
    let words = |w: &[u32]| -> Vec<u8> { w.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let want = words(&[0x36, 0x64, 0x37, 0x0d]);
    assert_eq!(compare_records(&want, &want, 4), RecordCompare::Equal);
    // A permutation of 4-byte records: same records, different order.
    let got = words(&[0x64, 0x36, 0x37, 0x0d]);
    assert_eq!(compare_records(&got, &want, 4), RecordCompare::Reordered { records: 4 });
    // As 8-byte records the pairs differ: (0x64,0x36) vs (0x36,0x64).
    assert_eq!(
        compare_records(&got, &want, 8),
        RecordCompare::Different { records: 2, only_ours: 1, only_reference: 1, tail_differs: false }
    );
    // A duplicated record is not a permutation (multiset, not set).
    let dup = words(&[0x36, 0x36, 0x37, 0x0d]);
    assert_eq!(
        compare_records(&dup, &want, 4),
        RecordCompare::Different { records: 4, only_ours: 1, only_reference: 1, tail_differs: false }
    );
    // A tail shorter than one record is compared byte by byte.
    let mut g2 = got.clone();
    g2.push(1);
    let mut w2 = want.clone();
    w2.push(1);
    assert_eq!(compare_records(&g2, &w2, 4), RecordCompare::Reordered { records: 4 });
    w2[16] = 2;
    assert!(matches!(compare_records(&g2, &w2, 4), RecordCompare::Different { only_ours: 0, tail_differs: true, .. }));
    // Different lengths and a zero record size never count as reordered.
    assert!(matches!(compare_records(&got[..12], &want, 4), RecordCompare::Different { .. }));
    assert!(matches!(compare_records(&got, &want, 0), RecordCompare::Different { .. }));
    assert!(RecordCompare::Reordered { records: 4 }.describe(4).contains("same records, different order"));

    let r = RecordRange::parse("0x10746e8880:16").unwrap();
    assert_eq!(r, RecordRange { address: 0x10746e8880, record_bytes: 16 });
    assert_eq!(RecordRange::parse("10746e8880:0x8").unwrap().record_bytes, 8);
    assert!(RecordRange::parse("0x1000").is_err());
    assert!(RecordRange::parse("0x1000:0").is_err());
    assert!(RecordRange::parse("zz:4").is_err());
    let specs = [RecordRange { address: 0x1010, record_bytes: 4 }];
    assert_eq!(RecordRange::within(&specs, 0x1000, 0x20), Some((0x10, 4)));
    assert_eq!(RecordRange::within(&specs, 0x1000, 0x10), None);
    assert_eq!(RecordRange::within(&specs, 0x1020, 0x10), None);
}
