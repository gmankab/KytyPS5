//! psvi-verify on synthetic data: a trace with synthetic gold sections, a synthetic oracle
//! dump, rendered passes through the interchange format, pass reports, summary, ratchet,
//! first divergence and golden-set statistics. Plus env-gated checks on the real golden set.

use psvi_trace::gold_convert::{GoldOptions, add_gold};
use psvi_trace::testing::write_synth_gold;
use psvi_trace::{EventRecord, FrameEntry, Trace, TraceWriter};
use psvi_verify::diverge::{Level, Levels, first_divergence};
use psvi_verify::pass::{LoadedPass, RenderedTarget, load_dir};
use psvi_verify::summary::{Ratchet, summarize};
use psvi_verify::{PassVerdict, TargetVerdict, Tolerance, TolerancePolicy, pass_report};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn tmp(name: &str) -> PathBuf {
    let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("psvi-verify")
        .join(name);
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn synth_trace(base: &Path) -> Trace {
    write_synth_gold(&base.join("cap")).unwrap();
    let mut w = TraceWriter::create(base.join("trace")).unwrap();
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
    add_gold(&base.join("cap"), &mut w, &GoldOptions { threads: 2 }).unwrap();
    w.finish().unwrap();
    Trace::open(base.join("trace")).unwrap()
}

/// ops.bin + snapshots for the synthetic passes (ops 0..12).
fn synth_oracle(dir: &Path) {
    std::fs::create_dir_all(dir.join("snapshots")).unwrap();
    let mut ops = vec![0u8; 13 * 1024];
    let mut snaps = Vec::new();
    let tdesc = |base: u64| -> [u32; 8] {
        [
            (base >> 8) as u32,
            ((base >> 40) & 0xff) as u32,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
    };
    let vdesc = |base: u64, n: u32| -> [u32; 8] {
        [
            base as u32,
            ((base >> 32) & 0xffff) as u32,
            n,
            0,
            0,
            0,
            0,
            0,
        ]
    };
    let mut snap = |op: u64, bufs: &[[u32; 8]], imgs: &[[u32; 8]]| {
        let mut core = Vec::new();
        for v in [bufs.len() as u32, imgs.len() as u32, 0, 0] {
            core.extend_from_slice(&v.to_le_bytes());
        }
        for d in bufs.iter().chain(imgs) {
            core.extend_from_slice(&8u32.to_le_bytes());
            for w in d {
                core.extend_from_slice(&w.to_le_bytes());
            }
        }
        let mut rec = Vec::new();
        rec.extend_from_slice(&op.to_le_bytes());
        rec.extend_from_slice(&0u32.to_le_bytes());
        rec.extend_from_slice(&0u32.to_le_bytes());
        rec.extend_from_slice(&0u64.to_le_bytes());
        rec.extend_from_slice(&0u64.to_le_bytes());
        rec.extend_from_slice(&1u32.to_le_bytes());
        rec.extend_from_slice(&(core.len() as u32).to_le_bytes());
        rec.extend_from_slice(&core);
        snaps.extend_from_slice(&0x504E_534Fu32.to_le_bytes());
        snaps.extend_from_slice(&(rec.len() as u32).to_le_bytes());
        snaps.extend_from_slice(&rec);
    };
    for i in 0..13u64 {
        let r = &mut ops[i as usize * 1024..(i as usize + 1) * 1024];
        r[0..8].copy_from_slice(&i.to_le_bytes());
        r[0x360..0x368].copy_from_slice(&u64::MAX.to_le_bytes());
        r[0x368..0x370].copy_from_slice(&u64::MAX.to_le_bytes());
        let (opcode, kind) = match i {
            0..=2 => (0x15u8, 2u8),
            8 => (0x24, 1),
            _ => (0x2D, 1),
        };
        r[0x14] = opcode;
        r[0x15] = kind;
        if i == 8 {
            r[0x360..0x368].copy_from_slice(&0xA000_0010u64.to_le_bytes());
        }
        if i == 11 {
            r[0x18..0x1C].copy_from_slice(&4u32.to_le_bytes());
        }
    }
    snap(1, &[vdesc(0xA000_0000, 0x100)], &[]);
    // Pass 2 samples pass 1's depth target, a GPU-state image and a GPU-written buffer.
    snap(
        10,
        &[vdesc(0x800_0100, 0x40)],
        &[tdesc(0x6000_0040), tdesc(0x1000_0000)],
    );
    std::fs::write(dir.join("ops.bin"), &ops).unwrap();
    std::fs::write(dir.join("snapshots/snapshots.bin"), &snaps).unwrap();
}

#[test]
fn golden_stats_on_synthetic_set() {
    let base = tmp("stats");
    let t = synth_trace(&base);
    synth_oracle(&base.join("oracle"));
    let st = psvi_verify::stats::gold_stats(&t, &base.join("oracle")).unwrap();
    assert_eq!(st.passes.len(), 4);
    assert_eq!(st.scene_extent, (64, 64));
    assert_eq!(st.display_extent, (32, 16));
    let p = |n: usize| &st.passes[n];
    assert_eq!(p(0).kind, "compute");
    assert_eq!((p(0).dispatches_direct, p(0).score), (3, None));
    assert_eq!(
        (p(1).draws_direct, p(1).draws_indirect, p(1).gpu_indirect),
        (6, 1, 1)
    );
    assert_eq!(p(1).targets, "c0:37:64x64 d:130:64x64");
    assert_eq!(
        (
            p(2).target_reads,
            p(2).gpu_state_reads,
            p(2).gpu_buffer_reads
        ),
        (1, 1, 1)
    );
    assert_eq!(p(2).not_executed.get(&4), Some(&1));
    assert_eq!(
        (p(2).loads_from.clone(), p(2).reads_from.clone(), p(2).depth),
        (vec![1], vec![1], 1)
    );
    assert_eq!(p(3).kind, "flip");
    assert_eq!(st.ranking, vec![1, 2]);
    let table = st.table();
    assert_eq!(table.lines().count(), 5);
    assert!(st.render(15).contains("rank pass"));
}

#[test]
fn pass_reports_summary_ratchet_divergence() {
    let base = tmp("reports");
    let t = synth_trace(&base);
    let g = t.gold();
    let p1 = &g.passes()[1];
    // Rendered = golden for pass 1 (through the interchange files), one texel off in pass 2.
    let targets: Vec<(RenderedTarget, Vec<u8>)> = p1
        .targets
        .iter()
        .map(|x| {
            let d = t.golden_bytes(&x.data).unwrap().to_vec();
            (RenderedTarget::like_golden(x, d.len()), d)
        })
        .collect();
    let out = base.join("rendered");
    LoadedPass::new(1, 0, 3, 9, targets).write(&out).unwrap();
    let p2 = &g.passes()[2];
    let mut d = t.golden_bytes(&p2.targets[0].data).unwrap().to_vec();
    let at = (5 * 64 + 7) * 4;
    d[at] = d[at].wrapping_add(9);
    LoadedPass::new(
        2,
        1,
        10,
        12,
        vec![(RenderedTarget::like_golden(&p2.targets[0], d.len()), d)],
    )
    .write(&out)
    .unwrap();
    let rendered = load_dir(&out).unwrap();
    assert_eq!(rendered.len(), 2);
    let reports: Vec<_> = g
        .passes()
        .iter()
        .filter(|p| p.kind == psvi_trace::PassKind::Pass)
        .map(|p| pass_report(&t, p, rendered.get(&p.pass), TolerancePolicy::PerClass))
        .collect();
    assert_eq!(reports[0].verdict, PassVerdict::NoGolden);
    assert_eq!(
        reports[1].verdict,
        PassVerdict::Matched,
        "{}",
        reports[1].render()
    );
    assert_eq!(reports[2].verdict, PassVerdict::Differing);
    assert_eq!(
        reports[2].targets[1].verdict,
        TargetVerdict::NoGolden {
            status: "lost".into()
        }
    );
    let r = reports[2].targets[0].result.as_ref().unwrap();
    assert_eq!((r.texels_failing, r.first), (1, Some((0, 7, 5))));
    // With a 1-LSB tolerance it still differs; a loose float epsilon accepts it.
    let loose = pass_report(
        &t,
        p2,
        rendered.get(&2),
        TolerancePolicy::Fixed(Tolerance::FloatEps { rel: 0.0, abs: 0.1 }),
    );
    assert_eq!(loose.verdict, PassVerdict::Matched);
    // Divergence: images level, pass 2.
    let div = first_divergence(
        g,
        &Levels {
            images: Some(&reports),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        (div.level, div.pass, div.first_op, div.last_op),
        (Level::Images, Some(2), 10, 12)
    );
    assert!(
        div.explanation.contains("first at (7,5)"),
        "{}",
        div.explanation
    );
    // Summary and ratchet.
    let mut safe = BTreeMap::new();
    safe.insert("indirect_unbounded".to_string(), 2u64);
    let s = summarize(g, &reports, safe, Some(true), Some(div));
    assert_eq!(
        (
            s.total.passes,
            s.total.matched,
            s.total.differing,
            s.total.no_golden
        ),
        (3, 1, 1, 1)
    );
    assert!(s.render().contains("first divergence"));
    let rat = Ratchet::from_summary(&s, "per-class");
    let text = serde_json::to_string(&rat).unwrap();
    assert!(!text.contains("0x5000"), "ratchet holds no addresses");
    assert!(rat.check(&s).ok());
    // Pass 1 regresses: rendered nothing.
    let worse: Vec<_> = reports
        .iter()
        .map(|r| {
            if r.pass == 1 {
                pass_report(&t, p1, None, TolerancePolicy::PerClass)
            } else {
                r.clone()
            }
        })
        .collect();
    let s2 = summarize(g, &worse, BTreeMap::new(), None, None);
    let c = rat.check(&s2);
    assert!(!c.ok());
    assert_eq!(c.regressions, vec![(1, PassVerdict::NotRendered)]);
    // Export a side-by-side of the differing target.
    let gi = psvi_verify::ImageRef::from_layout(
        p2.targets[0].format,
        p2.targets[0].aspect,
        &p2.targets[0].layout,
        t.golden_bytes(&p2.targets[0].data).unwrap(),
    );
    let lp = &rendered[&2];
    psvi_verify::export::write_side_by_side(
        &base.join("sbs.png"),
        &gi,
        &lp.image(0).unwrap(),
        0,
        Tolerance::Lsb1,
        Default::default(),
    )
    .unwrap();
    assert!(std::fs::metadata(base.join("sbs.png")).unwrap().len() > 50);
}

#[test]
fn interchange_rejects_bad_files() {
    let base = tmp("interchange");
    let p = LoadedPass::new(
        4,
        0,
        1,
        2,
        vec![(
            RenderedTarget {
                role: "color".into(),
                slot: 0,
                aspect: "color".into(),
                guest_address: "0x10".into(),
                format: 37,
                width: 2,
                height: 1,
                depth: 1,
                layers: 1,
                level: 0,
                base_layer: 0,
                row_bytes: 8,
                offset: 0,
                bytes: 8,
                xxh3: None,
            },
            vec![1, 2, 3, 4, 5, 6, 7, 8],
        )],
    );
    let m = p.write(&base).unwrap();
    let back = LoadedPass::read(&m).unwrap();
    assert_eq!(back.data[0], vec![1, 2, 3, 4, 5, 6, 7, 8]);
    // Corrupt data -> hash mismatch.
    std::fs::write(m.with_extension("bin"), [0u8; 8]).unwrap();
    assert!(LoadedPass::read(&m).is_err());
    // Truncated data -> out of bounds.
    std::fs::write(m.with_extension("bin"), [0u8; 4]).unwrap();
    assert!(LoadedPass::read(&m).is_err());
    // Wrong version.
    let text = std::fs::read_to_string(&m)
        .unwrap()
        .replace("\"version\": 1", "\"version\": 9");
    std::fs::write(&m, text).unwrap();
    assert!(
        LoadedPass::read(&m)
            .unwrap_err()
            .to_string()
            .contains("version 9")
    );
}

/// Real golden set: `PSVI_GOLD_TRACE=<trace with gold>` and `PSVI_GOLD_ORACLE=<oracle dir>`.
fn real() -> Option<(Trace, PathBuf)> {
    let (Ok(t), Ok(o)) = (
        std::env::var("PSVI_GOLD_TRACE"),
        std::env::var("PSVI_GOLD_ORACLE"),
    ) else {
        eprintln!(
            "skipped: set PSVI_GOLD_TRACE=<trace with gold sections> and PSVI_GOLD_ORACLE=<its oracle dir>"
        );
        return None;
    };
    Some((Trace::open(t).unwrap(), PathBuf::from(o)))
}

#[test]
fn real_registers_match_and_stats_run() {
    let Some((t, oracle)) = real() else { return };
    let t0 = std::time::Instant::now();
    let (f, _) = psvi_verify::regs::verify_trace_registers(&t, &oracle).unwrap();
    eprintln!(
        "registers: {} ops compared, {} mismatches in {:.2} s",
        f.ops_compared,
        f.op_mismatches,
        t0.elapsed().as_secs_f64()
    );
    assert!(f.ok(), "{}", f.text);
    let st = psvi_verify::stats::gold_stats(&t, &oracle).unwrap();
    assert_eq!(st.passes.len(), t.gold().passes().len());
    assert!(!st.ranking.is_empty());
}

#[test]
fn real_golden_against_itself_and_a_perturbed_copy() {
    let Some((t, _)) = real() else { return };
    let g = t.gold();
    // Every 25th pass with data: golden vs golden must match exactly.
    let mut reports = Vec::new();
    for p in g
        .passes()
        .iter()
        .filter(|p| p.kind == psvi_trace::PassKind::Pass)
        .step_by(25)
    {
        let targets: Vec<(RenderedTarget, Vec<u8>)> = p
            .targets
            .iter()
            .filter_map(|x| {
                t.golden_bytes(&x.data)
                    .map(|d| (RenderedTarget::like_golden(x, d.len()), d.to_vec()))
            })
            .collect();
        let lp = LoadedPass::new(p.pass, p.frame, p.first_op, p.last_op, targets);
        let r = pass_report(&t, p, Some(&lp), TolerancePolicy::Fixed(Tolerance::Exact));
        assert!(
            matches!(r.verdict, PassVerdict::Matched | PassVerdict::NoGolden),
            "{}",
            r.render()
        );
        reports.push(r);
    }
    // Perturb one texel of the first pass with a colour target.
    let p = g
        .passes()
        .iter()
        .find(|p| {
            p.targets
                .iter()
                .any(|x| x.role == psvi_trace::Role::Color && x.data.is_some())
        })
        .unwrap();
    let ti = p
        .targets
        .iter()
        .position(|x| x.role == psvi_trace::Role::Color && x.data.is_some())
        .unwrap();
    let x = &p.targets[ti];
    let mut d = t.golden_bytes(&x.data).unwrap().to_vec();
    let at = (x.layout.row_bytes as usize) * 100 + 200 * x.layout.texel_bytes as usize;
    d[at] ^= 0x80;
    let lp = LoadedPass::new(
        p.pass,
        p.frame,
        p.first_op,
        p.last_op,
        vec![(RenderedTarget::like_golden(x, d.len()), d)],
    );
    let r = pass_report(&t, p, Some(&lp), TolerancePolicy::PerClass);
    assert_eq!(r.verdict, PassVerdict::Differing, "{}", r.render());
    let div = first_divergence(
        g,
        &Levels {
            images: Some(std::slice::from_ref(&r)),
            ..Default::default()
        },
    )
    .unwrap();
    eprintln!("{}", div.explanation);
    assert!(div.explanation.contains("first at (200,100)"));
}

/// The one oracle reader (psvi-oracle) agrees with the readers it replaces (psvi-scan's
/// verify module, psvi-desc's oracle module) on the real dump.
#[test]
fn real_oracle_reader_parity() {
    let Ok(dir) = std::env::var("PSVI_GOLD_ORACLE") else {
        eprintln!("skipped: PSVI_GOLD_ORACLE not set");
        return;
    };
    let one = psvi_oracle::OracleDump::open(&dir).unwrap();
    let scan = psvi_scan::verify::OracleDump::open(&dir).unwrap();
    assert_eq!(one.ops.len(), scan.ops.len());
    for (a, b) in one.ops.iter().zip(&scan.ops) {
        assert_eq!(
            (
                a.ordinal,
                a.frame,
                a.queue,
                a.opcode,
                a.kind,
                a.status,
                a.packet_addr
            ),
            (
                b.ordinal, b.frame, b.queue, b.opcode, b.kind, b.status, b.packet
            )
        );
        assert_eq!(
            (a.hashes.cx, a.hashes.sh, a.hashes.uc, a.hashes.written),
            (b.hashes.cx, b.hashes.sh, b.hashes.uc, b.hashes.written)
        );
    }
    assert_eq!(one.segments.len(), scan.segments.len());
    for (a, b) in one.segments.iter().zip(&scan.segments) {
        assert_eq!(
            (a.seq, a.next_op, a.kind, a.addr, a.full_at),
            (b.seq, b.next_op, b.kind, b.addr, b.full_at)
        );
    }
    let desc = psvi_desc::oracle::parse_ops(
        &std::fs::read(std::path::Path::new(&dir).join("ops.bin")).unwrap(),
    )
    .unwrap();
    for (a, b) in one.ops.iter().zip(&desc) {
        let ca: Vec<(u64, u32, u32, u32)> = a
            .color_targets()
            .map(|c| (c.addr, c.vk_format, c.width, c.height))
            .collect();
        let cb: Vec<(u64, u32, u32, u32)> = b
            .colors
            .iter()
            .map(|c| (c.addr, c.vk_format, c.width, c.height))
            .collect();
        assert_eq!(ca, cb, "op {}", a.ordinal);
        assert_eq!(a.depth.present(), b.depth.is_some());
    }
    let snaps = one.snapshot_bytes().unwrap();
    let mut mine = Vec::new();
    psvi_oracle::for_each_snapshot(&snaps, |s| {
        let c = s.decode_core().unwrap_or_default();
        mine.push((
            s.op,
            s.slot,
            c.buffers.len(),
            c.images.iter().map(|d| d.words).collect::<Vec<_>>(),
        ));
    })
    .unwrap();
    let mut theirs = Vec::new();
    psvi_desc::oracle::for_each_snapshot(&snaps, |c| {
        theirs.push((
            c.op,
            c.slot,
            c.buffers.len(),
            c.images.iter().map(|d| d.words).collect::<Vec<_>>(),
        ))
    })
    .unwrap();
    assert_eq!(mine, theirs);
}

#[test]
fn real_op_ids_pair_with_oracle_ordinals() {
    let Some((t, oracle)) = real() else { return };
    let m = psvi_verify::regs::op_id_map(&t, &oracle).unwrap();
    let o = psvi_oracle::OracleDump::open(&oracle).unwrap();
    assert_eq!(m.len(), o.ops.len());
    let ids: Vec<_> = (0..m.len() as u64)
        .map(|i| m.get(i).expect("every oracle op has a scan op"))
        .collect();
    assert!(ids.windows(2).all(|w| w[0] < w[1]), "publish order");
    // The pass containing the frame's last op ends frame 0 (frames per the psvi-ir definition).
    eprintln!("first {:?} last {:?}", ids[0], ids[ids.len() - 1]);
}
