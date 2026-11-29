//! Comparison of one target with its golden image (psvi-verify presets) and the PNGs.

use psvi_trace::gold::{DataRef, DataStatus, GoldenPassBuffers, GoldenTarget};
use psvi_verify::export::{ToneMap, write_side_by_side};
use psvi_verify::{CompareResult, ImageRef, Tolerance, TolerancePolicy, compare};

use crate::Error;
use crate::frame::RunConfig;
use crate::gold::Texels;

/// One compared target.
pub struct TargetResult {
    pub name: String,
    pub result: CompareResult,
    /// The pass changed nothing (result == start image).
    pub unchanged_from_start: bool,
    pub png: Option<std::path::PathBuf>,
    pub lines: Vec<String>,
}

/// `png`: write the picture (also written whenever the target is outside tolerance).
pub fn compare_target(
    cfg: &RunConfig,
    t: &GoldenTarget,
    got: &[u8],
    want: &Texels<'_>,
    start: Option<&[u8]>,
    write_png: bool,
) -> Result<TargetResult, Error> {
    let e = |x: psvi_verify::Error| Error::Stage(format!("compare: {x}"));
    let name = format!("{}{}-{}", t.role.name(), t.slot, t.aspect.name());
    let policy = match &cfg.tolerance {
        Some(s) => TolerancePolicy::Fixed(
            Tolerance::parse(s).ok_or_else(|| Error::Input(format!("unknown tolerance {s}")))?,
        ),
        None => TolerancePolicy::PerClass,
    };
    let tol = policy.for_format(want.format, t.aspect);
    let gi = ImageRef::from_layout(want.format, t.aspect, &want.layout, want.bytes);
    let oi = ImageRef::from_layout(want.format, t.aspect, &want.layout, got);
    let r = compare(&gi, &oi, tol).map_err(e)?;
    let unchanged = start.is_some_and(|s| s == got);
    let mut lines = vec![format!("  {name} vs golden: {}", r.summary())];
    if !r.identical() {
        let worst = r.channels.iter().map(|c| c.max_diff).fold(0.0f64, f64::max);
        let mean = if r.channels.is_empty() {
            0.0
        } else {
            r.channels.iter().map(|c| c.mean_diff).sum::<f64>() / r.channels.len() as f64
        };
        lines.push(format!(
            "    max diff {worst:.4}, mean diff {mean:.3e}, PSNR {:.2} dB, failing box {:?}",
            r.psnr, r.bbox
        ));
    }
    if let Some(st) = start {
        let tb = (want.layout.texel_bytes.max(1)) as usize;
        let changed = |img: &[u8]| {
            img.chunks(tb)
                .zip(st.chunks(tb))
                .filter(|(a, b)| a != b)
                .count()
        };
        let rows = |img: &[u8]| -> Option<(usize, usize)> {
            let rb = want.layout.row_bytes.max(1) as usize;
            let ys: Vec<usize> = img
                .chunks(rb)
                .zip(st.chunks(rb))
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .map(|(y, _)| y)
                .collect();
            Some((*ys.first()?, *ys.last()?))
        };
        lines.push(format!(
            "    texels changed from the start image: PSVI {} (rows {:?}), reference {} (rows {:?})",
            changed(got),
            rows(got),
            changed(want.bytes),
            rows(want.bytes)
        ));
    }
    if unchanged {
        lines.push(
            "    note: result equals the start image (the pass's ops changed nothing)".into(),
        );
    }
    if start.is_some_and(|s| s == want.bytes) {
        lines.push("    note: the golden image equals the start image: the reference's ops did not change this target either (weak test)".into());
    }
    let mut png = None;
    if let Some(dir) = cfg
        .out
        .as_ref()
        .filter(|_| write_png || !r.within_tolerance())
    {
        let _ = std::fs::create_dir_all(dir);
        let input = match (cfg.frame, cfg.from) {
            (Some(f), _) => format!("-frame{f}-unassisted-inputs"),
            (None, Some(f)) => format!("-from{f:03}"),
            _ => String::new(),
        };
        let p = dir.join(format!(
            "pass{:03}-{name}{input}__left-reference_middle-PSVI_right-diff.png",
            cfg.pass
        ));
        let step = if t.layout.width > 2048 { 2 } else { 1 };
        write_side_by_side(
            &p,
            &gi,
            &oi,
            0,
            tol,
            ToneMap {
                step,
                ..Default::default()
            },
        )
        .map_err(e)?;
        lines.push(format!(
            "    picture (left reference | middle PSVI | right diff): {}",
            p.display()
        ));
        png = Some(p);
    }
    Ok(TargetResult {
        name,
        result: r,
        unchanged_from_start: unchanged,
        png,
        lines,
    })
}

/// First differing GPU-written buffer range of a pass against `golden/buffers/`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferDiff {
    pub address: u64,
    pub size: u64,
    pub writer_ops: Vec<u64>,
    pub first_offset: u64,
    pub got_byte: u8,
    pub want_byte: u8,
    pub diff_bytes: u64,
}

/// Per-pass buffer output comparison against `golden/buffers/`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BufferReport {
    pub total_ranges: usize,
    pub compared: usize,
    pub matching: usize,
    pub missing_in_arena: usize,
    pub first_diff: Option<BufferDiff>,
    pub lines: Vec<String>,
}

/// Compares each golden GPU-written buffer range of `pass` against PSVI's buffer contents,
/// recording the first differing range (if any).
pub fn compare_pass_buffers<'a>(
    pass: u32,
    golden: &GoldenPassBuffers,
    mut read_range: impl FnMut(u64, u64) -> Result<Option<Vec<u8>>, Error>,
    golden_bytes: impl Fn(&DataRef) -> Option<&'a [u8]>,
) -> Result<BufferReport, Error> {
    let mut rep = BufferReport {
        total_ranges: golden.ranges.len(),
        ..Default::default()
    };
    for r in &golden.ranges {
        if r.status != DataStatus::Ok || !r.data.is_some() {
            continue;
        }
        let Some(want) = golden_bytes(&r.data) else {
            continue;
        };
        let Some(got) = read_range(r.address, r.size)? else {
            rep.missing_in_arena += 1;
            continue;
        };
        rep.compared += 1;
        if got.as_slice() == want {
            rep.matching += 1;
            continue;
        }
        if rep.first_diff.is_none() {
            let mut first_offset = 0u64;
            let mut got_byte = 0u8;
            let mut want_byte = 0u8;
            let mut found = false;
            let mut diff_bytes = 0u64;
            let n = got.len().min(want.len());
            for i in 0..n {
                if got[i] != want[i] {
                    if !found {
                        first_offset = i as u64;
                        got_byte = got[i];
                        want_byte = want[i];
                        found = true;
                    }
                    diff_bytes += 1;
                }
            }
            diff_bytes += got.len().abs_diff(want.len()) as u64;
            rep.first_diff = Some(BufferDiff {
                address: r.address,
                size: r.size,
                writer_ops: r.writer_ops.clone(),
                first_offset,
                got_byte,
                want_byte,
                diff_bytes,
            });
        }
    }
    if rep.compared > 0 || rep.missing_in_arena > 0 {
        rep.lines.push(format!(
            "  buffers vs golden (pass {pass}): {}/{} matching ({} missing from arena, {} total recorded)",
            rep.matching, rep.compared, rep.missing_in_arena, rep.total_ranges
        ));
        if let Some(d) = &rep.first_diff {
            rep.lines.push(format!(
                "    first differing range: {:#x}+{} (writer_ops={:?}), first diff at +{:#x} (got {:#04x}, want {:#04x}), {} differing bytes",
                d.address, d.size, d.writer_ops, d.first_offset, d.got_byte, d.want_byte, d.diff_bytes
            ));
        }
    }
    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;
    use psvi_trace::gold::{GoldenBufferRange, PassEnd};

    #[test]
    fn compare_pass_buffers_reports_first_diff() {
        let b0 = vec![1u8, 2, 3, 4];
        let b1 = vec![10u8, 20, 30, 40];
        let b2 = vec![99u8, 98];
        let gb = GoldenPassBuffers {
            pass: 7,
            frame: 0,
            frame_pass: 7,
            first_op: 10,
            last_op: 15,
            end: PassEnd::Targets,
            selected: true,
            ranges: vec![
                GoldenBufferRange {
                    address: 0x1000,
                    size: 4,
                    writer_ops: vec![11],
                    status: DataStatus::Ok,
                    data: DataRef { offset: 0, bytes: 4, hash: 1 },
                    dedup: false,
                },
                GoldenBufferRange {
                    address: 0x2000,
                    size: 4,
                    writer_ops: vec![12, 13],
                    status: DataStatus::Ok,
                    data: DataRef { offset: 4096, bytes: 4, hash: 2 },
                    dedup: false,
                },
                GoldenBufferRange {
                    address: 0x3000,
                    size: 2,
                    writer_ops: vec![14],
                    status: DataStatus::Ok,
                    data: DataRef { offset: 8192, bytes: 2, hash: 3 },
                    dedup: false,
                },
            ],
        };
        let rep = compare_pass_buffers(
            7,
            &gb,
            |addr, _| match addr {
                0x1000 => Ok(Some(vec![1, 2, 3, 4])),
                0x2000 => Ok(Some(vec![10, 20, 99, 40])),
                0x3000 => Ok(Some(vec![0, 0])),
                _ => Ok(None),
            },
            |d| match d.offset {
                0 => Some(b0.as_slice()),
                4096 => Some(b1.as_slice()),
                8192 => Some(b2.as_slice()),
                _ => None,
            },
        )
        .unwrap();
        assert_eq!(rep.compared, 3);
        assert_eq!(rep.matching, 1);
        let diff = rep.first_diff.as_ref().unwrap();
        assert_eq!(diff.address, 0x2000);
        assert_eq!(diff.writer_ops, vec![12, 13]);
        assert_eq!(diff.first_offset, 2);
        assert_eq!(diff.got_byte, 99);
        assert_eq!(diff.want_byte, 30);
        assert_eq!(diff.diff_bytes, 1);
    }
}
