//! The verify module on a synthetic capture and a synthetic oracle dump.

use psvi_capture::Capture;
use psvi_capture::synth::{SynthCall, SynthCapture, direct_range};
use psvi_ir::{RegHashes, SegmentOutput};
use psvi_pm4::decode::Packet;
use psvi_pm4::encode::Builder;
use psvi_pm4::regs::RegSpace;
use psvi_scan::ScanConfig;
use psvi_scan::capture::{RunOptions, run_capture};
use psvi_scan::verify::{OPS_RECORD, OracleDump, SEGMENT_RECORD, verify_capture};

const BASE: u64 = 0x10_0000_0000;

fn bytes(dw: &[u32]) -> Vec<u8> {
    dw.iter().flat_map(|d| d.to_le_bytes()).collect()
}

fn op_record(ordinal: u64, opcode: u8, packet: u64, h: RegHashes) -> Vec<u8> {
    let mut r = vec![0u8; OPS_RECORD];
    r[0..8].copy_from_slice(&ordinal.to_le_bytes());
    r[0x14] = opcode;
    r[0x15] = 1;
    r[0x20..0x28].copy_from_slice(&packet.to_le_bytes());
    for (i, v) in [h.cx, h.sh, h.uc, h.written].iter().enumerate() {
        r[0x40 + 8 * i..0x48 + 8 * i].copy_from_slice(&v.to_le_bytes());
    }
    r
}

#[test]
fn verify_reports_the_first_mismatch_with_a_register_diff() {
    let mut b = Builder::new();
    b.push(Packet::SetReg {
        space: RegSpace::Context,
        index_form: false,
        offset: 0x200,
        values: &[1],
    });
    b.push(Packet::DrawIndexAuto {
        vertex_count: 3,
        initiator: 2,
    });
    b.push(Packet::SetReg {
        space: RegSpace::Sh,
        index_form: false,
        offset: 0x00C,
        values: &[7, 8],
    });
    b.push(Packet::DrawIndexAuto {
        vertex_count: 3,
        initiator: 2,
    });
    let mut s = SynthCapture {
        chunk_bytes: 4096,
        ..Default::default()
    };
    let mut mem = bytes(&b.dw);
    mem.resize(8192, 0);
    s.add_range(direct_range(BASE, 8192, 0), mem);
    s.push(SynthCall::Start(1));
    s.push(SynthCall::SuspendPoint);
    s.push(SynthCall::Submit {
        queue: 0,
        address: BASE,
        dwords: b.dw.len() as u32,
    });
    s.push(SynthCall::End);
    let root = std::env::temp_dir().join(format!("psvi-scan-verify-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let cap_dir = root.join("cap");
    s.write(&cap_dir).unwrap();
    let cap = Capture::open_with(
        &cap_dir,
        &psvi_capture::OpenOptions {
            cache_dir: None,
            ..Default::default()
        },
    )
    .unwrap();

    // The scan's own hashes become the oracle, then one is corrupted.
    let mut hashes = Vec::new();
    let opts = RunOptions {
        scan: ScanConfig {
            hash_every_op: true,
            ..Default::default()
        },
        measure: false,
        ..Default::default()
    };
    run_capture(&cap, &opts, |_, o: &SegmentOutput| {
        for h in &o.verify.op_hashes {
            hashes.push((o.ops[h.op as usize].packet(), h.hashes));
        }
    })
    .unwrap();
    assert_eq!(hashes.len(), 2);
    let oracle_dir = root.join("oracle");
    std::fs::create_dir_all(&oracle_dir).unwrap();
    let write = |hs: &[(u64, RegHashes)]| {
        let mut ops = Vec::new();
        for (i, (p, h)) in hs.iter().enumerate() {
            ops.extend(op_record(i as u64, 0x2D, *p, *h));
        }
        std::fs::write(oracle_dir.join("ops.bin"), ops).unwrap();
        std::fs::write(oracle_dir.join("segments.bin"), vec![0u8; SEGMENT_RECORD]).unwrap();
    };
    write(&hashes);
    let rep = verify_capture(
        &cap,
        &OracleDump::open(&oracle_dir).unwrap(),
        &ScanConfig::default(),
    )
    .unwrap();
    assert!(rep.ok(), "{}", rep.render());
    assert_eq!(rep.ops_compared, 2);

    let mut bad = hashes.clone();
    bad[1].1.sh ^= 1;
    write(&bad);
    let rep = verify_capture(
        &cap,
        &OracleDump::open(&oracle_dir).unwrap(),
        &ScanConfig::default(),
    )
    .unwrap();
    assert!(!rep.ok());
    let m = rep.first_op.clone().unwrap();
    assert_eq!((m.queue, m.nth, m.spaces.clone()), (0, 1, vec!["sh"]));
    // The diff names the two user-data registers written between the ops.
    let regs: Vec<(RegSpace, u32, Option<u32>)> =
        m.diff.iter().map(|d| (d.space, d.offset, d.scan)).collect();
    assert_eq!(
        regs,
        [
            (RegSpace::Sh, 0x00C, Some(7)),
            (RegSpace::Sh, 0x00D, Some(8))
        ]
    );
    assert!(rep.render().contains("first op mismatch"));

    // A truncated / garbage dump does not panic.
    std::fs::write(oracle_dir.join("ops.bin"), vec![0xffu8; 1500]).unwrap();
    let d = OracleDump::open(&oracle_dir).unwrap();
    assert_eq!(d.ops.len(), 1);
    let _ = verify_capture(&cap, &d, &ScanConfig::default()).unwrap();
    std::fs::remove_dir_all(&root).unwrap();
}
