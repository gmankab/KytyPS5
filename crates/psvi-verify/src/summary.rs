//! Frame summary (passes matched / differing / not rendered, safe-lane ops by reason), its
//! JSON form for regression tracking, and the ratchet file.
//!
//! **Ratchet file** (`psvi-ratchet`, version 1): one per trace, safe to check in because it
//! holds only op ordinals and hashes. It names the trace by [`trace_id`] (xxh3 over every
//! golden pass's number, op range, target-set signature and target data hashes) and records
//! per pass the expected verdict. A check fails on a regression: a pass expected to match
//! that no longer matches. Known mismatches and not-yet-rendered passes do not fail; a pass
//! that starts matching is reported as an improvement and, with [`Ratchet::tighten`], becomes
//! an expected match.

use crate::Error;
use crate::diverge::Divergence;
use crate::pass::{PassReport, PassVerdict, TargetVerdict};
use psvi_trace::{GoldIndex, PassKind};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// One pass line of a summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PassLine {
    pub pass: u32,
    pub frame: u32,
    pub first_op: i64,
    pub last_op: i64,
    pub verdict: PassVerdict,
    /// Target-set signature (hex) of the golden pass.
    pub signature: String,
    /// Texels outside tolerance over all targets.
    pub failing_texels: u64,
}

/// Per-frame counts.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Counts {
    pub passes: u64,
    pub matched: u64,
    pub differing: u64,
    pub not_rendered: u64,
    pub no_golden: u64,
}

impl Counts {
    fn add(&mut self, v: PassVerdict) {
        self.passes += 1;
        match v {
            PassVerdict::Matched => self.matched += 1,
            PassVerdict::Differing => self.differing += 1,
            PassVerdict::NotRendered => self.not_rendered += 1,
            PassVerdict::NoGolden => self.no_golden += 1,
        }
    }
}

/// A frame (or whole-trace) summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrameSummary {
    pub format: String,
    pub version: u32,
    pub trace_id: String,
    pub total: Counts,
    pub per_frame: BTreeMap<u32, Counts>,
    /// Safe-lane ops by reason (as the backend counts them).
    pub safe_lane: BTreeMap<String, u64>,
    /// Register-state verification result, if run.
    pub registers_ok: Option<bool>,
    pub first_divergence: Option<Divergence>,
    pub passes: Vec<PassLine>,
}

/// Title-neutral identity of a trace's golden set.
pub fn trace_id(gold: &GoldIndex) -> String {
    let mut b = Vec::new();
    for p in gold.passes() {
        b.extend_from_slice(&p.pass.to_le_bytes());
        b.extend_from_slice(&p.first_op.to_le_bytes());
        b.extend_from_slice(&p.last_op.to_le_bytes());
        b.extend_from_slice(&p.signature.to_le_bytes());
        for t in &p.targets {
            b.extend_from_slice(&t.data.hash.to_le_bytes());
        }
    }
    format!("{:016x}", xxhash_rust::xxh3::xxh3_64(&b))
}

/// Builds the summary of a trace's golden passes (flip entries excluded) from pass reports;
/// passes without a report count as not rendered (or no golden when they hold no data).
pub fn summarize(
    gold: &GoldIndex,
    reports: &[PassReport],
    safe_lane: BTreeMap<String, u64>,
    registers_ok: Option<bool>,
    first_divergence: Option<Divergence>,
) -> FrameSummary {
    let by_pass: BTreeMap<u32, &PassReport> = reports.iter().map(|r| (r.pass, r)).collect();
    let mut total = Counts::default();
    let mut per_frame: BTreeMap<u32, Counts> = BTreeMap::new();
    let mut passes = Vec::new();
    for p in gold.passes().iter().filter(|p| p.kind == PassKind::Pass) {
        let (verdict, failing) = match by_pass.get(&p.pass) {
            Some(r) => (
                r.verdict,
                r.targets
                    .iter()
                    .filter(|t| t.verdict == TargetVerdict::Differs)
                    .filter_map(|t| t.result.as_ref())
                    .map(|r| r.texels_failing)
                    .sum(),
            ),
            None => {
                let has_data = p.targets.iter().any(|t| t.data.is_some());
                (
                    if has_data {
                        PassVerdict::NotRendered
                    } else {
                        PassVerdict::NoGolden
                    },
                    0,
                )
            }
        };
        total.add(verdict);
        per_frame.entry(p.frame).or_default().add(verdict);
        passes.push(PassLine {
            pass: p.pass,
            frame: p.frame,
            first_op: p.first_op,
            last_op: p.last_op,
            verdict,
            signature: format!("{:016x}", p.signature),
            failing_texels: failing,
        });
    }
    FrameSummary {
        format: "psvi-frame-summary".into(),
        version: 1,
        trace_id: trace_id(gold),
        total,
        per_frame,
        safe_lane,
        registers_ok,
        first_divergence,
        passes,
    }
}

impl FrameSummary {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }

    /// The table for humans.
    pub fn render(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!("trace {}\n", self.trace_id));
        s.push_str("frame  passes  matched  differing  not-rendered  no-golden\n");
        let line = |name: String, c: &Counts| {
            format!(
                "{name:<6} {:>6}  {:>7}  {:>9}  {:>12}  {:>9}\n",
                c.passes, c.matched, c.differing, c.not_rendered, c.no_golden
            )
        };
        for (f, c) in &self.per_frame {
            s.push_str(&line(f.to_string(), c));
        }
        s.push_str(&line("all".into(), &self.total));
        if !self.safe_lane.is_empty() {
            let total: u64 = self.safe_lane.values().sum();
            s.push_str(&format!("safe-lane ops: {total}"));
            for (k, v) in &self.safe_lane {
                s.push_str(&format!("  {k} {v}"));
            }
            s.push('\n');
        } else {
            s.push_str("safe-lane ops: 0\n");
        }
        if let Some(ok) = self.registers_ok {
            s.push_str(&format!(
                "register state: {}\n",
                if ok {
                    "matches the reference"
                } else {
                    "DIFFERS"
                }
            ));
        }
        if let Some(d) = &self.first_divergence {
            s.push_str(&format!(
                "first divergence ({:?}, ops {}..{}): {}\n",
                d.level, d.first_op, d.last_op, d.explanation
            ));
        }
        s
    }
}

/// Expected state of one pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Expect {
    Match,
    Mismatch,
    NotRendered,
    NoGolden,
}

impl Expect {
    fn of(v: PassVerdict) -> Self {
        match v {
            PassVerdict::Matched => Self::Match,
            PassVerdict::Differing => Self::Mismatch,
            PassVerdict::NotRendered => Self::NotRendered,
            PassVerdict::NoGolden => Self::NoGolden,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RatchetPass {
    pub pass: u32,
    pub first_op: i64,
    pub last_op: i64,
    pub signature: String,
    pub expect: Expect,
}

/// The expectation file of one trace.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ratchet {
    pub format: String,
    pub version: u32,
    pub trace_id: String,
    /// Tolerance policy the expectations were recorded with (informational).
    pub tolerance: String,
    pub passes: Vec<RatchetPass>,
}

/// Result of a ratchet check.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RatchetCheck {
    pub trace_mismatch: bool,
    /// Passes expected to match that do not: (pass, now).
    pub regressions: Vec<(u32, PassVerdict)>,
    /// Passes that match but were not expected to.
    pub improvements: Vec<u32>,
    /// Passes in the summary the ratchet does not know, or whose op range changed.
    pub unknown: Vec<u32>,
}

impl RatchetCheck {
    pub fn ok(&self) -> bool {
        !self.trace_mismatch && self.regressions.is_empty()
    }

    pub fn render(&self) -> String {
        if self.trace_mismatch {
            return "ratchet: FAILED: the ratchet file belongs to a different trace\n".into();
        }
        let mut s = format!(
            "ratchet: {} ({} regressions, {} improvements, {} unknown passes)\n",
            if self.ok() { "ok" } else { "FAILED" },
            self.regressions.len(),
            self.improvements.len(),
            self.unknown.len()
        );
        for (p, v) in &self.regressions {
            s.push_str(&format!(
                "  regression: pass {p} expected to match, now {}\n",
                v.name()
            ));
        }
        if !self.improvements.is_empty() {
            s.push_str(&format!(
                "  improvements (run with --tighten to record): passes {:?}\n",
                self.improvements
            ));
        }
        s
    }
}

impl Ratchet {
    pub const FORMAT: &'static str = "psvi-ratchet";

    /// Records the current verdicts as expectations.
    pub fn from_summary(s: &FrameSummary, tolerance: &str) -> Self {
        Self {
            format: Self::FORMAT.into(),
            version: 1,
            trace_id: s.trace_id.clone(),
            tolerance: tolerance.into(),
            passes: s
                .passes
                .iter()
                .map(|p| RatchetPass {
                    pass: p.pass,
                    first_op: p.first_op,
                    last_op: p.last_op,
                    signature: p.signature.clone(),
                    expect: Expect::of(p.verdict),
                })
                .collect(),
        }
    }

    pub fn check(&self, s: &FrameSummary) -> RatchetCheck {
        let mut c = RatchetCheck {
            trace_mismatch: self.trace_id != s.trace_id,
            ..Default::default()
        };
        let exp: BTreeMap<u32, &RatchetPass> = self.passes.iter().map(|p| (p.pass, p)).collect();
        for p in &s.passes {
            match exp.get(&p.pass) {
                Some(e)
                    if e.first_op == p.first_op
                        && e.last_op == p.last_op
                        && e.signature == p.signature =>
                {
                    if e.expect == Expect::Match && p.verdict != PassVerdict::Matched {
                        c.regressions.push((p.pass, p.verdict));
                    } else if e.expect != Expect::Match && p.verdict == PassVerdict::Matched {
                        c.improvements.push(p.pass);
                    }
                }
                _ => c.unknown.push(p.pass),
            }
        }
        c
    }

    /// Promotes improvements to expected matches (never demotes).
    pub fn tighten(&self, s: &FrameSummary) -> Self {
        let mut r = self.clone();
        let now: BTreeMap<u32, PassVerdict> =
            s.passes.iter().map(|p| (p.pass, p.verdict)).collect();
        for p in &mut r.passes {
            if now.get(&p.pass) == Some(&PassVerdict::Matched) {
                p.expect = Expect::Match;
            }
        }
        r
    }

    pub fn read(path: &Path) -> Result<Self, Error> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::Invalid(format!("{}: {e}", path.display())))?;
        let r: Self = serde_json::from_str(&text)
            .map_err(|e| Error::Invalid(format!("{}: {e}", path.display())))?;
        if r.format != Self::FORMAT || r.version != 1 {
            return Err(Error::Invalid(format!(
                "{}: not a {} v1 file",
                path.display(),
                Self::FORMAT
            )));
        }
        Ok(r)
    }

    pub fn write(&self, path: &Path) -> Result<(), Error> {
        let text = serde_json::to_string_pretty(self).map_err(|e| Error::Invalid(e.to_string()))?;
        std::fs::write(path, text + "\n")
            .map_err(|e| Error::Invalid(format!("{}: {e}", path.display())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn summary(verdicts: &[PassVerdict]) -> FrameSummary {
        FrameSummary {
            format: "psvi-frame-summary".into(),
            version: 1,
            trace_id: "00000000000000aa".into(),
            total: Counts::default(),
            per_frame: BTreeMap::new(),
            safe_lane: BTreeMap::new(),
            registers_ok: None,
            first_divergence: None,
            passes: verdicts
                .iter()
                .enumerate()
                .map(|(i, v)| PassLine {
                    pass: i as u32,
                    frame: 0,
                    first_op: i as i64 * 10,
                    last_op: i as i64 * 10 + 9,
                    verdict: *v,
                    signature: format!("{i:016x}"),
                    failing_texels: 0,
                })
                .collect(),
        }
    }

    #[test]
    fn ratchet_flags_regressions_only() {
        use PassVerdict::*;
        let base = summary(&[Matched, Differing, NotRendered, Matched]);
        let r = Ratchet::from_summary(&base, "per-class");
        assert!(r.check(&base).ok());
        // Pass 0 regresses; pass 1 and 2 improve; pass 3 stays.
        let now = summary(&[Differing, Matched, Matched, Matched]);
        let c = r.check(&now);
        assert!(!c.ok());
        assert_eq!(c.regressions, vec![(0, Differing)]);
        assert_eq!(c.improvements, vec![1, 2]);
        // Known mismatches that get worse or stay unrendered do not fail.
        let c = r.check(&summary(&[Matched, NotRendered, Differing, Matched]));
        assert!(c.ok(), "{}", c.render());
        // Tighten records the improvements.
        let t = r.tighten(&summary(&[Matched, Matched, NotRendered, Matched]));
        assert_eq!(t.passes[1].expect, Expect::Match);
        assert!(
            !t.check(&summary(&[Matched, Differing, NotRendered, Matched]))
                .ok()
        );
        // Another trace.
        let mut other = base.clone();
        other.trace_id = "bb".into();
        assert!(r.check(&other).trace_mismatch);
        // Changed op range = unknown, not a regression.
        let mut moved = summary(&[Differing, Differing, NotRendered, Matched]);
        moved.passes[0].first_op = 1;
        let c = r.check(&moved);
        assert!(c.ok() && c.unknown == vec![0]);
        // File round trip carries only ordinals, hashes and verdicts.
        let dir = std::env::temp_dir().join(format!("psvi-verify-ratchet-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        r.write(&dir.join("r.json")).unwrap();
        assert_eq!(Ratchet::read(&dir.join("r.json")).unwrap(), r);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn table_renders() {
        use PassVerdict::*;
        let mut s = summary(&[Matched, Differing]);
        s.total = Counts {
            passes: 2,
            matched: 1,
            differing: 1,
            ..Default::default()
        };
        s.safe_lane.insert("unsupported_format".into(), 3);
        let t = s.render();
        assert!(t.contains("all         2        1          1"), "{t}");
        assert!(t.contains("safe-lane ops: 3  unsupported_format 3"));
        assert!(s.to_json().contains("\"trace_id\""));
    }
}
