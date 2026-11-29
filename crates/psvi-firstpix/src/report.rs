//! Comparison of one target with its golden image (psvi-verify presets) and the PNGs.

use psvi_trace::gold::GoldenTarget;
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
