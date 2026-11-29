//! Variant table for GPU-side selection (API only, off unless a table is handed to
//! [`crate::programs::Programs::set_variants`]): per program (shader code hash), the translate
//! flags (`KYTY_SHADER_TRANSLATE_*`) whose translation reads GPU-produced descriptor words in
//! the shader instead of in the CPU walk, and the status measured on the reference sets.
//!
//! File: tab-separated with a header row, as `psvi-gpudep --variant-table` writes it (per set:
//! `set frame program kind call flags late_stages walk_independent module_independent ...`) or
//! as the merged table (`program flags status late_stages module_independent walk_independent
//! ...`). The status of a per-set row follows the merge rule: `variant` when module and walk are
//! independent in every late stage, `variant-partial` when only the module is, else `default`.
//! Rows of one program from several sets combine (a program is `variant` only if every row is).

use rustc_hash::FxHashMap;
use std::path::Path;

/// What the table says about a program.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum VariantStatus {
    /// Keep the default module (and the GPU-dependence refusal).
    Default,
    /// Module and plan independent of GPU-produced values; some descriptor values are still
    /// GPU-produced (their producer must finish before binding).
    Partial,
    /// Module, plan and walk independent of GPU-produced values.
    Variant,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VariantEntry {
    pub flags: u32,
    pub status: VariantStatus,
}

/// Program code hash -> entry.
#[derive(Clone, Debug, Default)]
pub struct VariantTable {
    entries: FxHashMap<u64, VariantEntry>,
}

impl VariantTable {
    pub fn load(path: &Path) -> crate::Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| crate::Error::Io(path.display().to_string(), e))?;
        Self::parse(&text)
    }

    pub fn parse(text: &str) -> crate::Result<Self> {
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let head: Vec<&str> = lines
            .next()
            .ok_or_else(|| crate::Error::Input("variant table: empty".into()))?
            .split('\t')
            .collect();
        let col = |n: &str| head.iter().position(|h| *h == n);
        let bad = |what: &str| crate::Error::Input(format!("variant table: {what}"));
        let (Some(cp), Some(cf)) = (col("program"), col("flags")) else {
            return Err(bad("needs columns program and flags"));
        };
        let (cs, cl, cm, cw) = (
            col("status"),
            col("late_stages"),
            col("module_independent"),
            col("walk_independent"),
        );
        let mut t = Self::default();
        for (n, l) in lines.enumerate() {
            let r: Vec<&str> = l.split('\t').collect();
            let get = |c: usize| {
                r.get(c)
                    .copied()
                    .ok_or_else(|| bad(&format!("row {n}: short")))
            };
            let program = u64::from_str_radix(get(cp)?, 16)
                .map_err(|_| bad(&format!("row {n}: program not hex")))?;
            let flags: u32 = get(cf)?
                .split(',')
                .next()
                .unwrap_or("")
                .parse()
                .map_err(|_| bad(&format!("row {n}: flags")))?;
            let status = if let Some(c) = cs {
                match get(c)? {
                    "variant" => VariantStatus::Variant,
                    "variant-partial" => VariantStatus::Partial,
                    _ => VariantStatus::Default,
                }
            } else {
                let num = |c: Option<usize>| -> crate::Result<u64> {
                    let c = c.ok_or_else(|| bad("needs status or late/module/walk columns"))?;
                    get(c)?.parse().map_err(|_| bad(&format!("row {n}: count")))
                };
                let (late, mi, wi) = (num(cl)?, num(cm)?, num(cw)?);
                if mi == late && wi == late {
                    VariantStatus::Variant
                } else if mi == late {
                    VariantStatus::Partial
                } else {
                    VariantStatus::Default
                }
            };
            let e = VariantEntry { flags, status };
            t.entries
                .entry(program)
                .and_modify(|o| {
                    o.status = o.status.min(status);
                    if o.flags != flags {
                        o.status = VariantStatus::Default;
                    }
                })
                .or_insert(e);
        }
        Ok(t)
    }

    /// The entry of a program (code hash).
    pub fn lookup(&self, program: u64) -> Option<VariantEntry> {
        self.entries.get(&program).copied()
    }

    /// Programs whose status is variant or variant-partial.
    pub fn selectable(&self) -> usize {
        self.entries
            .values()
            .filter(|e| e.status != VariantStatus::Default && e.flags != 0)
            .count()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_both_formats() {
        let per_set = "set\tframe\tprogram\tkind\tcall\tflags\tlate_stages\twalk_independent\tmodule_independent\n\
                       g\t0\t02c26c676bc3b24a\tcompute\t0\t3\t4\t4\t4\n\
                       g\t0\t0694e576c9f34090\tcompute\t1\t1\t2\t0\t2\n\
                       g\t0\t0000000000000001\tmesh\t0\t3\t5\t1\t2\n\
                       h\t0\t02c26c676bc3b24a\tcompute\t0\t3\t2\t1\t2\n";
        let t = VariantTable::parse(per_set).unwrap();
        assert_eq!(t.len(), 3);
        // Combined over sets: the weaker status.
        assert_eq!(
            t.lookup(0x02c26c676bc3b24a),
            Some(VariantEntry {
                flags: 3,
                status: VariantStatus::Partial
            })
        );
        assert_eq!(
            t.lookup(0x0694e576c9f34090).unwrap().status,
            VariantStatus::Partial
        );
        assert_eq!(t.lookup(1).unwrap().status, VariantStatus::Default);
        assert_eq!(t.selectable(), 2);
        let merged = "program\tflags\tstatus\tlate_stages\n0f28200e45df66db\t3\tvariant\t11\n";
        let t = VariantTable::parse(merged).unwrap();
        assert_eq!(
            t.lookup(0x0f28200e45df66db).unwrap().status,
            VariantStatus::Variant
        );
        assert!(VariantTable::parse("x\ty\n1\t2\n").is_err());
    }
}
