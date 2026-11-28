//! First-divergence search across levels: register state per op, resolved bindings per op and
//! stage, and pass images in pass order. Given what each level found, report the earliest op
//! range where PSVI departs from the reference, at the lowest level that explains it.
//!
//! Ordering: a register or binding finding at op `n` is placed at `n`; an image finding can
//! only be observed at the end of its pass, so it is placed at the pass's last op (its range
//! is the whole pass). The earliest placement wins; on a tie the lower level (registers, then
//! bindings, then images) wins, because it is the more specific explanation.
//!
//! Binding input: psvi-resolve compares a resolved stage with the oracle snapshot
//! (`psvi_resolve::verify::compare` -> `Vec<Diff { class, detail }>`); this module takes those
//! results as plain records ([`BindingDiff`], one per difference with the op ordinal and stage
//! slot), read from JSON lines so the resolve stage need not be linked here.

use crate::Error;
use crate::pass::{PassReport, PassVerdict, TargetVerdict};
use crate::regs::RegisterFinding;
use psvi_trace::GoldIndex;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// One binding difference at (op, stage slot), as psvi-resolve's comparison reports it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BindingDiff {
    /// Oracle op ordinal.
    pub ordinal: u64,
    /// Oracle stage slot (graphics: 0 VS/LS, 1 HS, 2 ES/TES, 3 PS; compute: 0).
    pub slot: u32,
    /// Difference class (module_id, specialization, buffer, image, sampler, flat_srt, ...).
    pub class: String,
    pub detail: String,
}

/// What the binding level found.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BindingFinding {
    /// (op, stage) pairs compared (0 if unknown).
    pub compared: u64,
    pub diffs: Vec<BindingDiff>,
}

impl BindingFinding {
    /// Reads JSON lines: [`BindingDiff`] objects, optionally a line `{"compared": N}`.
    pub fn read_jsonl(path: &Path) -> Result<Self, Error> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::Invalid(format!("{}: {e}", path.display())))?;
        let mut f = Self::default();
        for (i, line) in text
            .lines()
            .enumerate()
            .filter(|(_, l)| !l.trim().is_empty())
        {
            let v: serde_json::Value = serde_json::from_str(line)
                .map_err(|e| Error::Invalid(format!("{}:{}: {e}", path.display(), i + 1)))?;
            if let Some(n) = v.get("compared").and_then(|n| n.as_u64())
                && v.get("ordinal").is_none()
            {
                f.compared = n;
                continue;
            }
            f.diffs.push(
                serde_json::from_value(v)
                    .map_err(|e| Error::Invalid(format!("{}:{}: {e}", path.display(), i + 1)))?,
            );
        }
        Ok(f)
    }

    pub fn first(&self) -> Option<&BindingDiff> {
        self.diffs.iter().min_by_key(|d| (d.ordinal, d.slot))
    }
}

/// The level a divergence was found at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    Registers,
    Bindings,
    Images,
}

/// The earliest departure.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Divergence {
    pub level: Level,
    /// Op range of the departure (one op for registers / bindings, the pass for images).
    pub first_op: u64,
    pub last_op: u64,
    /// The golden pass containing it, and its frame.
    pub pass: Option<u32>,
    pub frame: Option<u32>,
    /// Scan op identity of the first and last op (psvi-ir `OpId`: segment, op, queue, frame),
    /// when an [`crate::regs::OpIdMap`] was given.
    pub first_op_id: Option<psvi_ir::OpId>,
    pub last_op_id: Option<psvi_ir::OpId>,
    pub explanation: String,
}

/// What each level contributed (None = level not run).
#[derive(Clone, Copy, Debug, Default)]
pub struct Levels<'a> {
    pub registers: Option<&'a RegisterFinding>,
    pub bindings: Option<&'a BindingFinding>,
    /// Pass reports in pass order.
    pub images: Option<&'a [PassReport]>,
    /// Oracle ordinal -> scan op identity, to name ops the way every stage does.
    pub op_ids: Option<&'a crate::regs::OpIdMap>,
}

fn reg_name(space: &str, offset: u32) -> String {
    let base = match space {
        "cx" => 0xA000,
        "sh" => 0x2C00,
        "uc" => 0xC000,
        _ => 0,
    };
    format!("{space}:{offset:#05x} (reg {:#06x})", base + offset)
}

fn hex(v: Option<u32>) -> String {
    v.map_or("unset".into(), |x| format!("{x:#010x}"))
}

/// Finds the earliest departure; `None` when no level found one.
pub fn first_divergence(gold: &GoldIndex, levels: &Levels<'_>) -> Option<Divergence> {
    let mut cands: Vec<(u64, Level, Divergence)> = Vec::new();
    let locate = |op: u64| gold.pass_of_op(op).map(|p| (p.pass, p.frame));
    if let Some(r) = levels.registers
        && let Some(op) = r.first_op
    {
        let loc = locate(op);
        let mut s = format!(
            "op {op}{}: register state differs from the reference in {}",
            loc.map_or(String::new(), |(p, f)| format!(
                " (golden pass {p}, frame {f})"
            )),
            if r.spaces.is_empty() {
                "?".into()
            } else {
                r.spaces.join(", ")
            }
        );
        let shown: Vec<String> = r
            .diff
            .iter()
            .filter(|d| d.scan != d.oracle && d.oracle.is_some())
            .chain(r.diff.iter().filter(|d| d.oracle.is_none()))
            .take(8)
            .map(|d| {
                format!(
                    "{} scan {} reference {} (before {})",
                    reg_name(&d.space, d.offset),
                    hex(d.scan),
                    hex(d.oracle),
                    hex(d.before)
                )
            })
            .collect();
        if !shown.is_empty() {
            s.push_str(&format!(
                "; {}{}",
                shown.join("; "),
                if r.diff.len() > shown.len() {
                    format!("; {} more", r.diff.len() - shown.len())
                } else {
                    String::new()
                }
            ));
        }
        cands.push((
            op,
            Level::Registers,
            Divergence {
                level: Level::Registers,
                first_op: op,
                last_op: op,
                pass: loc.map(|l| l.0),
                frame: loc.map(|l| l.1),
                first_op_id: None,
                last_op_id: None,
                explanation: s,
            },
        ));
    }
    if let Some(b) = levels.bindings
        && let Some(d) = b.first()
    {
        let loc = locate(d.ordinal);
        let same = b.diffs.iter().filter(|x| x.ordinal == d.ordinal).count();
        let s = format!(
            "op {} stage slot {}{}: binding {} differs: {}{}",
            d.ordinal,
            d.slot,
            loc.map_or(String::new(), |(p, f)| format!(
                " (golden pass {p}, frame {f})"
            )),
            d.class,
            d.detail,
            if same > 1 {
                format!(" ({} differences at this op)", same)
            } else {
                String::new()
            }
        );
        cands.push((
            d.ordinal,
            Level::Bindings,
            Divergence {
                level: Level::Bindings,
                first_op: d.ordinal,
                last_op: d.ordinal,
                pass: loc.map(|l| l.0),
                frame: loc.map(|l| l.1),
                first_op_id: None,
                last_op_id: None,
                explanation: s,
            },
        ));
    }
    if let Some(reports) = levels.images
        && let Some(p) = reports.iter().find(|p| p.verdict == PassVerdict::Differing)
    {
        let first = p.first_op.max(0) as u64;
        let last = p.last_op.max(p.first_op).max(0) as u64;
        let mut parts = Vec::new();
        for t in &p.targets {
            match (&t.verdict, &t.result) {
                (TargetVerdict::Differs, Some(r)) => {
                    let at = r.first.map_or(String::new(), |(pl, x, y)| {
                        format!(
                            ", first at ({x},{y}){}",
                            if r.planes > 1 {
                                format!(" plane {pl}")
                            } else {
                                String::new()
                            }
                        )
                    });
                    let bb = r.bbox.map_or(String::new(), |b| {
                        format!(", box x {}..{} y {}..{}", b.x0, b.x1, b.y0, b.y1)
                    });
                    let ch: Vec<String> = r
                        .channels
                        .iter()
                        .filter(|c| c.max_diff > 0.0)
                        .map(|c| format!("{} max {:.4}", c.letter, c.max_diff))
                        .collect();
                    parts.push(format!(
                        "target {} ({} {} vk {} {}x{}): {} of {} texels outside {}{bb}{at}; {}",
                        t.index,
                        t.role,
                        t.slot,
                        t.format,
                        t.width,
                        t.height,
                        r.texels_failing,
                        r.texels,
                        r.tolerance.name(),
                        ch.join(", ")
                    ));
                }
                (TargetVerdict::Incomparable { reason }, _) => parts.push(format!(
                    "target {} ({} {}): not comparable: {reason}",
                    t.index, t.role, t.slot
                )),
                (TargetVerdict::NotRendered, _) => parts.push(format!(
                    "target {} ({} {}): not rendered",
                    t.index, t.role, t.slot
                )),
                _ => {}
            }
        }
        let s = format!(
            "pass {} (frame {}, ops {}..{}) differs: {}",
            p.pass,
            p.frame,
            p.first_op,
            p.last_op,
            parts.join("; ")
        );
        cands.push((
            last,
            Level::Images,
            Divergence {
                level: Level::Images,
                first_op: first,
                last_op: last,
                pass: Some(p.pass),
                frame: Some(p.frame),
                first_op_id: None,
                last_op_id: None,
                explanation: s,
            },
        ));
    }
    cands.sort_by_key(|c| (c.0, c.1));
    cands.into_iter().next().map(|c| {
        let mut d = c.2;
        if let Some(m) = levels.op_ids {
            d.first_op_id = m.get(d.first_op);
            d.last_op_id = m.get(d.last_op);
            if let Some(id) = d.first_op_id {
                d.explanation.push_str(&format!(
                    " [scan op: segment {} op {} queue {} frame {}]",
                    id.segment, id.op, id.queue, id.frame
                ));
            }
        }
        d
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compare::{BBox, CompareResult, Tolerance};
    use crate::pass::TargetReport;
    use crate::regs::RegisterDiff;

    fn image_report(pass: u32, first: i64, last: i64, differs: bool) -> PassReport {
        PassReport {
            pass,
            frame: 0,
            first_op: first,
            last_op: last,
            verdict: if differs {
                PassVerdict::Differing
            } else {
                PassVerdict::Matched
            },
            targets: vec![TargetReport {
                index: 0,
                role: "color".into(),
                slot: 0,
                aspect: "color".into(),
                format: 37,
                width: 8,
                height: 8,
                verdict: if differs {
                    TargetVerdict::Differs
                } else {
                    TargetVerdict::Match { identical: true }
                },
                result: Some(CompareResult {
                    format: 37,
                    format_name: "R8G8B8A8Unorm".into(),
                    width: 8,
                    height: 8,
                    planes: 1,
                    tolerance: Tolerance::Lsb1,
                    texels: 64,
                    texels_not_identical: 3,
                    texels_failing: if differs { 3 } else { 0 },
                    bbox: Some(BBox {
                        x0: 1,
                        y0: 2,
                        x1: 3,
                        y1: 4,
                        plane0: 0,
                        plane1: 0,
                    }),
                    first: Some((0, 1, 2)),
                    channels: vec![],
                    psnr: 30.0,
                }),
            }],
        }
    }

    #[test]
    fn earliest_level_wins() {
        let gold = GoldIndex::default();
        let regs = RegisterFinding {
            first_op: Some(50),
            spaces: vec!["cx".into()],
            diff: vec![RegisterDiff {
                space: "cx".into(),
                offset: 0x123,
                before: Some(1),
                scan: Some(2),
                oracle: Some(3),
            }],
            op_mismatches: 1,
            ..Default::default()
        };
        let binds = BindingFinding {
            compared: 10,
            diffs: vec![
                BindingDiff {
                    ordinal: 40,
                    slot: 3,
                    class: "image".into(),
                    detail: "image[2]: dw1 1!=2".into(),
                },
                BindingDiff {
                    ordinal: 45,
                    slot: 0,
                    class: "buffer".into(),
                    detail: String::new(),
                },
            ],
        };
        let imgs = vec![image_report(0, 0, 30, false), image_report(1, 31, 60, true)];
        let all = Levels {
            registers: Some(&regs),
            bindings: Some(&binds),
            images: Some(&imgs),
            op_ids: None,
        };
        let d = first_divergence(&gold, &all).unwrap();
        assert_eq!((d.level, d.first_op), (Level::Bindings, 40));
        // With an op-id map the report names the scan op.
        let ids: Vec<psvi_ir::OpId> = (0..100).map(|i| psvi_ir::OpId::new(7, i, 0, 0)).collect();
        let map = crate::regs::OpIdMap::pair(&[(0, ids)], &[0; 100]);
        let d = first_divergence(
            &gold,
            &Levels {
                op_ids: Some(&map),
                ..all
            },
        )
        .unwrap();
        assert_eq!(d.first_op_id, Some(psvi_ir::OpId::new(7, 40, 0, 0)));
        assert!(
            d.explanation
                .contains("[scan op: segment 7 op 40 queue 0 frame 0]")
        );
        assert!(d.explanation.contains("image[2]"), "{}", d.explanation);
        // Without bindings: registers at 50 lie inside the differing pass (31..60): registers.
        let d = first_divergence(
            &gold,
            &Levels {
                bindings: None,
                ..all
            },
        )
        .unwrap();
        assert_eq!(d.level, Level::Registers);
        assert!(
            d.explanation
                .contains("cx:0x123 (reg 0xa123) scan 0x00000002 reference 0x00000003"),
            "{}",
            d.explanation
        );
        // Registers after the differing pass: the image level is the earliest.
        let late = RegisterFinding {
            first_op: Some(70),
            ..regs.clone()
        };
        let d = first_divergence(
            &gold,
            &Levels {
                registers: Some(&late),
                bindings: None,
                images: Some(&imgs),
                op_ids: None,
            },
        )
        .unwrap();
        assert_eq!(
            (d.level, d.first_op, d.last_op, d.pass),
            (Level::Images, 31, 60, Some(1))
        );
        assert!(
            d.explanation
                .contains("3 of 64 texels outside lsb1, box x 1..3 y 2..4, first at (1,2)"),
            "{}",
            d.explanation
        );
        // Tie at the pass end: registers win.
        let tie = RegisterFinding {
            first_op: Some(60),
            ..regs
        };
        let d = first_divergence(
            &gold,
            &Levels {
                registers: Some(&tie),
                bindings: None,
                images: Some(&imgs),
                op_ids: None,
            },
        )
        .unwrap();
        assert_eq!(d.level, Level::Registers);
        assert!(first_divergence(&gold, &Levels::default()).is_none());
    }

    #[test]
    fn binding_jsonl() {
        let dir = std::env::temp_dir().join(format!("psvi-verify-bind-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("b.jsonl");
        std::fs::write(&p, "{\"compared\": 7}\n{\"ordinal\":9,\"slot\":3,\"class\":\"sampler\",\"detail\":\"x\"}\n\n").unwrap();
        let f = BindingFinding::read_jsonl(&p).unwrap();
        assert_eq!(
            (f.compared, f.diffs.len(), f.first().unwrap().ordinal),
            (7, 1, 9)
        );
        std::fs::write(&p, "{\"ordinal\":\"x\"}\n").unwrap();
        assert!(BindingFinding::read_jsonl(&p).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
