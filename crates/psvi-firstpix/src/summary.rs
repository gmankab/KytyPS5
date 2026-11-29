//! Whole-frame summary: psvi-verify pass reports from the run's outcomes, the frame summary,
//! the ratchet file and the progress meter (passes rendered unassisted and matching).

use std::collections::BTreeMap;
use std::path::Path;

use psvi_trace::Trace;
use psvi_verify::pass::{PassReport, PassVerdict, TargetReport, TargetVerdict};
use psvi_verify::summary::{FrameSummary, Ratchet, summarize};

use crate::frame::RunReport;

/// The progress meter and the summary.
pub struct FrameResult {
    pub summary: FrameSummary,
    /// Passes rendered by PSVI (not assisted) whose every target matched.
    pub unassisted_matching: u32,
    /// STRICT meter: of those, the ones with no golden data anywhere upstream (every input from
    /// PSVI's own output, guest memory or the frame-start GPU state).
    pub strict_matching: u32,
    /// Matching, but golden data reached an input (through an assisted pass).
    pub assisted_upstream_matching: u32,
    /// Of those, the ones before the first differing or assisted pass (nothing taken from golden
    /// on the way).
    pub leading_matching: u32,
    pub assisted: u32,
    /// Of the assisted (not rendered) passes: those blocked only because they read a side
    /// effect of a skipped pass.
    pub upstream_missing: u32,
    pub differing: u32,
    /// First pass that differs or had to be assisted, with why.
    pub first_divergence: Option<(u32, String)>,
    /// Skip reasons by category.
    pub reasons: BTreeMap<String, u64>,
}

/// A skip reason without op numbers and addresses (category for counting).
pub fn reason_category(r: &str) -> String {
    let r = r
        .split_once(": ")
        .map_or(r, |(a, b)| if a.starts_with("op ") { b } else { r });
    let words: Vec<String> = r
        .split_whitespace()
        .take(9)
        .map(|w| {
            if w.chars().any(|c| c.is_ascii_digit()) {
                "#".to_string()
            } else {
                w.to_string()
            }
        })
        .collect();
    words.join(" ")
}

pub fn frame_result(trace: &Trace, rep: &RunReport) -> FrameResult {
    let mut reports = Vec::new();
    let mut reasons: BTreeMap<String, u64> = BTreeMap::new();
    let (mut ok, mut lead, mut assisted, mut differing, mut strict) = (0, 0, 0, 0, 0);
    let mut first: Option<(u32, String)> = None;
    let mut upstream_missing = 0;
    for o in &rep.passes {
        let Some(g) = trace
            .gold()
            .passes()
            .iter()
            .find(|p| p.pass == o.pass && p.kind == psvi_trace::gold::PassKind::Pass)
        else {
            continue;
        };
        if let Some(r) = &o.skipped {
            assisted += 1;
            if r.starts_with("upstream-missing") {
                upstream_missing += 1;
            }
            *reasons.entry(reason_category(r)).or_default() += 1;
            if first.is_none() {
                first = Some((o.pass, format!("assisted: {r}")));
            }
            reports.push(PassReport {
                pass: o.pass,
                frame: g.frame,
                first_op: g.first_op,
                last_op: g.last_op,
                verdict: PassVerdict::NotRendered,
                targets: Vec::new(),
            });
            continue;
        }
        let mut targets = Vec::new();
        let mut all = true;
        for (i, t) in o.targets.iter().enumerate() {
            let m = t.result.within_tolerance();
            all &= m;
            targets.push(TargetReport {
                index: i,
                role: t.name.clone(),
                slot: 0,
                aspect: String::new(),
                format: 0,
                width: 0,
                height: 0,
                verdict: if m {
                    TargetVerdict::Match {
                        identical: t.result.identical(),
                    }
                } else {
                    TargetVerdict::Differs
                },
                result: Some(t.result.clone()),
            });
        }
        let verdict = if o.targets.is_empty() {
            PassVerdict::NoGolden
        } else if all && o.rejected == 0 {
            PassVerdict::Matched
        } else {
            PassVerdict::Differing
        };
        match verdict {
            PassVerdict::Matched => {
                ok += 1;
                if !o.golden_upstream {
                    strict += 1;
                }
                if first.is_none() {
                    lead += 1;
                }
            }
            PassVerdict::Differing => {
                differing += 1;
                if first.is_none() {
                    let why = if o.rejected > 0 {
                        format!("{} ops rejected by record", o.rejected)
                    } else {
                        "targets differ".to_string()
                    };
                    first = Some((o.pass, why));
                }
            }
            _ => {}
        }
        reports.push(PassReport {
            pass: o.pass,
            frame: g.frame,
            first_op: g.first_op,
            last_op: g.last_op,
            verdict,
            targets,
        });
    }
    // Passes of other frames are not part of the run: summarize over the run's passes only.
    let frames: Vec<u32> = reports.iter().map(|r| r.frame).collect();
    let mut summary = summarize(trace.gold(), &reports, reasons.clone(), None, None);
    summary.passes.retain(|p| frames.contains(&p.frame));
    summary.per_frame.retain(|f, _| frames.contains(f));
    if let Some(c) = summary.per_frame.values().next() {
        summary.total = c.clone();
    }
    FrameResult {
        summary,
        unassisted_matching: ok,
        strict_matching: strict,
        assisted_upstream_matching: ok - strict,
        leading_matching: lead,
        assisted,
        upstream_missing,
        differing,
        first_divergence: first,
        reasons,
    }
}

/// Writes the frame summary JSON and the ratchet file next to the pictures.
pub fn write(dir: &Path, frame: u32, r: &FrameResult, tolerance: &str) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(
        dir.join(format!("frame{frame}-summary.json")),
        r.summary.to_json(),
    )?;
    Ratchet::from_summary(&r.summary, tolerance)
        .write(&dir.join(format!("frame{frame}-ratchet.json")))
        .map_err(|e| std::io::Error::other(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn categories_drop_numbers() {
        assert_eq!(
            reason_category("op 123: texture 0x80: sampled levels [3] not in the capture"),
            "texture # sampled levels # not in the capture"
        );
        assert_eq!(
            reason_category("slot 0: binding kind address_page_table not wired yet"),
            "slot # binding kind address_page_table not wired yet"
        );
    }
}
