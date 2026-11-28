//! Oracle reader: field offsets on synthetic records, robustness, and (env-gated) the real
//! dump against its own summary counts (`PSVI_ORACLE_DIR=<oracle dir>`).

use psvi_oracle::*;

fn put32(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}
fn put64(b: &mut [u8], o: usize, v: u64) {
    b[o..o + 8].copy_from_slice(&v.to_le_bytes());
}

#[test]
fn op_fields_at_documented_offsets() {
    let mut b = vec![0u8; OP_RECORD];
    put64(&mut b, 0, 42);
    put32(&mut b, 8, 1);
    put32(&mut b, 0xC, 2);
    b[0x14] = 0x24;
    b[0x15] = 1;
    put32(&mut b, 0x18, status::ZERO_WORK);
    put32(&mut b, 0x1C, op_flags::INDIRECT | op_flags::TARGETS);
    put64(&mut b, 0x20, 0x1234);
    put64(&mut b, 0x40, 0xaa);
    put64(&mut b, 0x58, 0xdd);
    put64(&mut b, 0x60 + 6 * 8, 0xc0de);
    let s3 = 0xA0 + 3 * SLOT_BYTES;
    put64(&mut b, s3 + 0x10, 77);
    put32(&mut b, s3 + 0x3C, 5);
    put32(&mut b, s3 + 0x4C, 1);
    put64(&mut b, 0x1E0, 0xfeed);
    put32(&mut b, 0x1E8, 2);
    for i in 0..8 {
        put64(
            &mut b,
            0x1F0 + 32 * i,
            if i < 2 {
                0x1000 * (i as u64 + 1)
            } else {
                NONE64
            },
        );
    }
    put32(&mut b, 0x1F0 + 32 + 8, 97);
    put64(&mut b, 0x2F0, 0x9000);
    put32(&mut b, 0x314, 3);
    put32(&mut b, 0x318 + 8, 2560f32.to_bits());
    put32(&mut b, 0x330, (-4i32) as u32);
    put32(&mut b, 0x350, 7);
    put64(&mut b, 0x360, 0x5555);
    put32(&mut b, 0x37C, 9);
    let r = OpRecord::parse(&b).unwrap();
    assert_eq!(
        (r.ordinal, r.frame, r.flip, r.opcode, r.kind),
        (42, 1, 2, 0x24, 1)
    );
    assert!(r.is_draw() && r.is_indirect() && !r.executed());
    assert_eq!(
        (r.packet_addr, r.hashes.cx, r.hashes.written, r.raw_pgm[6]),
        (0x1234, 0xaa, 0xdd, 0xc0de)
    );
    assert!(r.slots[3].present() && !r.slots[0].present());
    assert_eq!((r.slots[3].module_id, r.slots[3].n_images), (77, 5));
    assert_eq!(r.pipeline_key_hash, 0xfeed);
    let c: Vec<_> = r.color_targets().collect();
    assert_eq!((c.len(), c[1].addr, c[1].vk_format), (2, 0x2000, 97));
    assert!(r.depth.present());
    assert_eq!(r.depth.depth_flags, 3);
    assert_eq!(r.viewport[2], 2560.0);
    assert_eq!(r.scissor.0, -4);
    assert_eq!(
        (r.params[0], r.indirect_args_addr, r.segment_seq),
        (7, 0x5555, 9)
    );
    assert_eq!(status::name(r.status), "zero_work");
    assert!(parse_ops(&b[..1000]).is_err());
}

#[test]
fn snapshots_and_sync() {
    let mut core = Vec::new();
    for v in [1u32, 1, 0, 2] {
        core.extend_from_slice(&v.to_le_bytes());
    }
    for d in 0..2u32 {
        core.extend_from_slice(&4u32.to_le_bytes());
        for w in 0..8u32 {
            core.extend_from_slice(&(d * 100 + w).to_le_bytes());
        }
    }
    core.extend_from_slice(&11u32.to_le_bytes());
    core.extend_from_slice(&12u32.to_le_bytes());
    let mut rec = Vec::new();
    rec.extend_from_slice(&5u64.to_le_bytes());
    rec.extend_from_slice(&3u32.to_le_bytes());
    rec.extend_from_slice(&4u32.to_le_bytes());
    rec.extend_from_slice(&99u64.to_le_bytes());
    rec.extend_from_slice(&0x7000u64.to_le_bytes());
    rec.extend_from_slice(&1u32.to_le_bytes());
    rec.extend_from_slice(&(core.len() as u32).to_le_bytes());
    rec.extend_from_slice(&core);
    rec.extend_from_slice(&2u32.to_le_bytes());
    rec.extend_from_slice(&8u32.to_le_bytes());
    rec.extend_from_slice(&[1, 0, 0, 0, 2, 0, 0, 0]);
    let mut b = Vec::new();
    b.extend_from_slice(&SNAPSHOT_MAGIC.to_le_bytes());
    b.extend_from_slice(&(rec.len() as u32).to_le_bytes());
    b.extend_from_slice(&rec);
    let mut seen = Vec::new();
    assert_eq!(
        for_each_snapshot(&b, |s| seen.push((
            s.op,
            s.slot,
            s.module_id,
            s.decode_core().unwrap(),
            s.user_data_words()
        )))
        .unwrap(),
        1
    );
    let (op, slot, m, c, ud) = &seen[0];
    assert_eq!((*op, *slot, *m), (5, 3, 99));
    assert_eq!(
        (
            c.buffers.len(),
            c.images.len(),
            c.images[0].words[1],
            c.flat.clone()
        ),
        (1, 1, 101, vec![11, 12])
    );
    assert_eq!(c.buffers[0].as_nine()[0], 4);
    assert_eq!(ud, &vec![1, 2]);
    // Truncations and garbage never panic.
    for cut in 0..b.len() {
        let _ = for_each_snapshot(&b[..cut], |s| {
            let _ = s.decode_core();
        });
    }
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..2000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let mut c = b.clone();
        let i = (x as usize) % c.len();
        c[i] ^= (x >> 40) as u8 | 1;
        let _ = for_each_snapshot(&c, |s| {
            let _ = s.decode_core();
        });
        let _ = Core::parse(&c[(x as usize >> 8) % c.len()..]);
    }
    let mut s = vec![0u8; SYNC_RECORD];
    s[0x1C] = 2;
    s[0x30] = 7;
    let r = parse_sync(&s).unwrap();
    assert_eq!((r[0].kind, r[0].value), (sync_kind::WAIT_REG_MEM, 7));
    assert!(parse_sync(&s[..10]).is_err());
    assert!(FullRegisters::parse(&[0u8; 10]).is_err());
}

#[test]
fn real_dump_matches_its_summary() {
    let Ok(dir) = std::env::var("PSVI_ORACLE_DIR") else {
        eprintln!("skipped: PSVI_ORACLE_DIR=<oracle dir> not set");
        return;
    };
    let d = OracleDump::open(&dir).unwrap();
    let summary = std::fs::read_to_string(std::path::Path::new(&dir).join("summary.json")).unwrap();
    let num = |key: &str| -> u64 {
        let at = summary.find(&format!("\"{key}\":")).unwrap() + key.len() + 3;
        summary[at..]
            .trim_start()
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .unwrap()
            .parse()
            .unwrap()
    };
    assert_eq!(d.ops.len() as u64, num("ops"));
    assert_eq!(d.segments.len() as u64, num("segments"));
    assert_eq!(d.sync.len() as u64, num("sync"));
    assert!(d.ops.iter().enumerate().all(|(i, o)| o.ordinal == i as u64));
    let snaps = d.snapshot_bytes().unwrap();
    let mut bad_core = 0;
    let n = for_each_snapshot(&snaps, |s| {
        if !s.core.is_empty() && s.decode_core().is_err() {
            bad_core += 1;
        }
    })
    .unwrap();
    assert_eq!(n as u64, num("snapshot_records"));
    assert_eq!(bad_core, 0);
    if let Some(seg) = d.segments.iter().find(|s| s.full_at.is_some()) {
        let f = d.full_registers(seg).unwrap().unwrap();
        assert_eq!(f.values[2].len(), 16384);
    }
}
