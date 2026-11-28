//! Workspace checks. [`layers`] holds the one layer table of ARCHITECTURE §4.4 and
//! [`check_metadata`] tests every workspace crate's dependencies against it, from the output
//! of `cargo metadata --format-version 1 --no-deps`.
//!
//! Checked: normal and build dependencies (optional ones too) on other workspace crates.
//! Dev-dependencies are not checked: tests may use any crate (they are not linked into
//! dependents). Crates missing from the table are reported as unclassified, not as violations.

#![forbid(unsafe_code)]

pub mod layers;

use layers::{LAYERS, OPEN_VIOLATIONS, SAME_LAYER_EDGES, allowed_layers, layer_of};
use serde_json::Value;
use std::path::Path;
use std::process::Command;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("cargo metadata: {0}")]
    Metadata(String),
    #[error("cargo metadata output: {0}")]
    Json(String),
}

/// One dependency edge that breaks the layer rules.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Violation {
    pub krate: String,
    pub layer: u8,
    pub dep: String,
    pub dep_layer: u8,
    /// Listed in [`OPEN_VIOLATIONS`]: (owner, fix). Still a violation.
    pub tracked: Option<(&'static str, &'static str)>,
}

impl std::fmt::Display for Violation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} (layer {} {}) depends on {} (layer {} {})",
            self.krate,
            self.layer,
            layers::LAYER_NAMES[self.layer as usize],
            self.dep,
            self.dep_layer,
            layers::LAYER_NAMES[self.dep_layer as usize]
        )?;
        if let Some((owner, fix)) = self.tracked {
            write!(f, " [owner {owner}: {fix}]")?;
        }
        Ok(())
    }
}

/// The result of a check.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub crates: usize,
    pub edges: usize,
    pub violations: Vec<Violation>,
    /// Workspace crates not in the layer table.
    pub unclassified: Vec<String>,
    /// Entries of [`OPEN_VIOLATIONS`] that no longer occur (remove them).
    pub stale_exceptions: Vec<(&'static str, &'static str)>,
}

impl Report {
    /// Violations not tracked in [`OPEN_VIOLATIONS`] (new debt).
    pub fn failures(&self) -> impl Iterator<Item = &Violation> {
        self.violations.iter().filter(|v| v.tracked.is_none())
    }

    /// No violation at all (what ARCHITECTURE requires; `check-deps` exit status).
    pub fn ok(&self) -> bool {
        self.violations.is_empty()
    }

    /// No violation beyond the tracked ones (the workspace test's condition).
    pub fn no_new_violations(&self) -> bool {
        self.failures().next().is_none()
    }

    pub fn render(&self) -> String {
        let mut s = format!(
            "{} workspace crates, {} dependency edges checked\n",
            self.crates, self.edges
        );
        for v in &self.violations {
            s += &format!(
                "  {}: {v}\n",
                if v.tracked.is_some() {
                    "VIOLATION (tracked)"
                } else {
                    "VIOLATION (new)"
                }
            );
        }
        for c in &self.unclassified {
            s += &format!("  unclassified: {c} (add it to psvi-xtask/src/layers.rs)\n");
        }
        for (a, b) in &self.stale_exceptions {
            s += &format!("  stale exception: {a} -> {b} no longer occurs (remove it)\n");
        }
        s += if self.ok() {
            "dependency direction: OK\n"
        } else {
            "dependency direction: FAILED\n"
        };
        s
    }
}

/// Checks the output of `cargo metadata --format-version 1 --no-deps`.
pub fn check_metadata(meta: &Value) -> Result<Report, Error> {
    let members: Vec<&Value> = meta["packages"]
        .as_array()
        .ok_or_else(|| Error::Json("no packages array".into()))?
        .iter()
        .collect();
    let names: Vec<&str> = members.iter().filter_map(|p| p["name"].as_str()).collect();
    let mut rep = Report {
        crates: members.len(),
        ..Default::default()
    };
    let mut seen_exceptions = Vec::new();
    for p in &members {
        let Some(name) = p["name"].as_str() else {
            continue;
        };
        let Some(layer) = layer_of(name) else {
            rep.unclassified.push(name.to_string());
            continue;
        };
        for d in p["dependencies"].as_array().into_iter().flatten() {
            let Some(dep) = d["name"].as_str() else {
                continue;
            };
            // Only workspace crates; dev-dependencies are not part of the layering.
            if !names.contains(&dep) || d["kind"].as_str() == Some("dev") {
                continue;
            }
            rep.edges += 1;
            let Some(dep_layer) = layer_of(dep) else {
                continue;
            };
            let ok = allowed_layers(layer).contains(&dep_layer)
                || SAME_LAYER_EDGES
                    .iter()
                    .any(|(a, b, _)| *a == name && *b == dep);
            if ok {
                continue;
            }
            let tracked = OPEN_VIOLATIONS
                .iter()
                .find(|(a, b, _, _)| *a == name && *b == dep)
                .map(|(a, b, owner, fix)| {
                    seen_exceptions.push((*a, *b));
                    (*owner, *fix)
                });
            rep.violations.push(Violation {
                krate: name.to_string(),
                layer,
                dep: dep.to_string(),
                dep_layer,
                tracked,
            });
        }
    }
    rep.stale_exceptions = OPEN_VIOLATIONS
        .iter()
        .filter(|(a, b, _, _)| names.contains(a) && !seen_exceptions.contains(&(*a, *b)))
        .map(|(a, b, _, _)| (*a, *b))
        .collect();
    rep.unclassified.sort();
    debug_assert!(
        LAYERS
            .iter()
            .all(|(_, l)| (*l as usize) < layers::LAYER_NAMES.len())
    );
    Ok(rep)
}

/// Runs `cargo metadata` for the workspace of `manifest` (a Cargo.toml path) and checks it.
pub fn check_workspace(cargo: &str, manifest: &Path) -> Result<Report, Error> {
    let out = Command::new(cargo)
        .args([
            "metadata",
            "--format-version",
            "1",
            "--no-deps",
            "--offline",
            "--manifest-path",
        ])
        .arg(manifest)
        .output()
        .map_err(|e| Error::Metadata(e.to_string()))?;
    if !out.status.success() {
        return Err(Error::Metadata(
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ));
    }
    let meta: Value =
        serde_json::from_slice(&out.stdout).map_err(|e| Error::Json(e.to_string()))?;
    check_metadata(&meta)
}
