//! Rendered-target interchange (how the record stage hands its pass results over) and the
//! pass-level report against a golden pass.
//!
//! **Interchange format** (`psvi-rendered-pass`, version 1): per pass a JSON manifest
//! `pass-NNNNN.json` and one raw data file `pass-NNNNN.bin` beside it holding every target's
//! texels back to back. Texels are in the layout golden data uses (tightly packed rows of
//! `row_bytes`, then rows per depth slice, slices, layers), in the `VkFormat` named by
//! `format`, depth and stencil as separate targets (depth: D16 2 bytes, X8D24 4 bytes,
//! D32 float 4 bytes; stencil 1 byte). Manifest:
//!
//! ```json
//! {"format":"psvi-rendered-pass","version":1,"pass":12,"frame":0,"first_op":340,"last_op":411,
//!  "targets":[{"role":"color","slot":0,"aspect":"color","guest_address":"0x1000",
//!              "format":37,"width":2560,"height":1440,"depth":1,"layers":1,"level":0,
//!              "base_layer":0,"row_bytes":10240,"offset":0,"bytes":14745600,
//!              "xxh3":"5966c801c23bdfcb"}]}
//! ```
//!
//! `role` is color / depth / stencil / display, `slot` the colour attachment slot (0 for the
//! others); targets are matched to golden targets by (role, slot, aspect). Addresses are hex
//! strings (JSON numbers lose precision above 2^53). `xxh3` (of the target's bytes) is
//! optional and checked when present.

use crate::Error;
use crate::compare::{CompareResult, ImageRef, Tolerance, compare};
use crate::texel::texel_format;
use psvi_trace::{Aspect, DataStatus, GoldenPass, GoldenTarget, Role, TexelLayout, Trace};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const RENDERED_FORMAT: &str = "psvi-rendered-pass";
pub const RENDERED_VERSION: u32 = 1;

fn one() -> u32 {
    1
}

/// One rendered target in a manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderedTarget {
    pub role: String,
    #[serde(default)]
    pub slot: u32,
    pub aspect: String,
    #[serde(default)]
    pub guest_address: String,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    #[serde(default = "one")]
    pub depth: u32,
    #[serde(default = "one")]
    pub layers: u32,
    #[serde(default)]
    pub level: u32,
    #[serde(default)]
    pub base_layer: u32,
    pub row_bytes: u32,
    /// Byte offset in the pass's data file.
    #[serde(default)]
    pub offset: u64,
    pub bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xxh3: Option<String>,
}

impl RenderedTarget {
    /// A target description for `data` with the layout of a golden target (convenience for
    /// producers that render exactly what the golden pass holds).
    pub fn like_golden(g: &GoldenTarget, data_len: usize) -> Self {
        Self {
            role: g.role.name().into(),
            slot: g.slot,
            aspect: g.aspect.name().into(),
            guest_address: format!("{:#x}", g.guest_address),
            format: g.format,
            width: g.layout.width,
            height: g.layout.height,
            depth: g.layout.depth,
            layers: g.layout.layers,
            level: g.layout.level,
            base_layer: g.layout.base_layer,
            row_bytes: g.layout.row_bytes,
            offset: 0,
            bytes: data_len as u64,
            xxh3: None,
        }
    }

    pub fn role(&self) -> Option<Role> {
        Role::parse(&self.role)
    }
    pub fn aspect(&self) -> Option<Aspect> {
        Aspect::parse(&self.aspect)
    }
    fn layout(&self) -> TexelLayout {
        TexelLayout {
            level: self.level,
            base_layer: self.base_layer,
            layers: self.layers,
            width: self.width,
            height: self.height,
            depth: self.depth,
            texel_bytes: 0,
            block_w: 1,
            block_h: 1,
            row_bytes: self.row_bytes,
        }
    }
}

/// A pass manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderedPass {
    pub format: String,
    pub version: u32,
    pub pass: u32,
    #[serde(default)]
    pub frame: u32,
    #[serde(default)]
    pub first_op: i64,
    #[serde(default)]
    pub last_op: i64,
    pub targets: Vec<RenderedTarget>,
}

/// A manifest with its target data loaded.
#[derive(Clone, Debug)]
pub struct LoadedPass {
    pub manifest: RenderedPass,
    pub data: Vec<Vec<u8>>,
}

pub fn manifest_path(dir: &Path, pass: u32) -> PathBuf {
    dir.join(format!("pass-{pass:05}.json"))
}

fn io(p: &Path, e: impl std::fmt::Display) -> Error {
    Error::Invalid(format!("{}: {e}", p.display()))
}

impl LoadedPass {
    /// Builds a pass from targets and their bytes (offsets are assigned on write).
    pub fn new(
        pass: u32,
        frame: u32,
        first_op: i64,
        last_op: i64,
        targets: Vec<(RenderedTarget, Vec<u8>)>,
    ) -> Self {
        let (t, d): (Vec<_>, Vec<_>) = targets.into_iter().unzip();
        Self {
            manifest: RenderedPass {
                format: RENDERED_FORMAT.into(),
                version: RENDERED_VERSION,
                pass,
                frame,
                first_op,
                last_op,
                targets: t,
            },
            data: d,
        }
    }

    /// Writes `pass-NNNNN.json` and `pass-NNNNN.bin` into `dir`; returns the manifest path.
    pub fn write(&self, dir: &Path) -> Result<PathBuf, Error> {
        std::fs::create_dir_all(dir).map_err(|e| io(dir, e))?;
        let mut m = self.manifest.clone();
        let mut blob = Vec::new();
        for (t, d) in m.targets.iter_mut().zip(&self.data) {
            t.offset = blob.len() as u64;
            t.bytes = d.len() as u64;
            t.xxh3 = Some(format!("{:016x}", xxhash_rust::xxh3::xxh3_64(d)));
            blob.extend_from_slice(d);
        }
        let mp = manifest_path(dir, m.pass);
        let bp = mp.with_extension("bin");
        std::fs::write(&bp, &blob).map_err(|e| io(&bp, e))?;
        let text = serde_json::to_string_pretty(&m).map_err(|e| io(&mp, e))?;
        std::fs::write(&mp, text).map_err(|e| io(&mp, e))?;
        Ok(mp)
    }

    /// Reads a manifest and its data file (checks format, version, bounds and hashes).
    pub fn read(manifest: &Path) -> Result<Self, Error> {
        let text = std::fs::read_to_string(manifest).map_err(|e| io(manifest, e))?;
        let m: RenderedPass = serde_json::from_str(&text).map_err(|e| io(manifest, e))?;
        if m.format != RENDERED_FORMAT {
            return Err(io(manifest, format!("not a {RENDERED_FORMAT} manifest")));
        }
        if m.version != RENDERED_VERSION {
            return Err(io(
                manifest,
                format!(
                    "version {}, this reader knows {RENDERED_VERSION}",
                    m.version
                ),
            ));
        }
        let bp = manifest.with_extension("bin");
        let blob = if m.targets.is_empty() {
            Vec::new()
        } else {
            std::fs::read(&bp).map_err(|e| io(&bp, e))?
        };
        let mut data = Vec::with_capacity(m.targets.len());
        for (i, t) in m.targets.iter().enumerate() {
            let s = usize::try_from(t.offset).ok();
            let e = s.and_then(|s| s.checked_add(usize::try_from(t.bytes).ok()?));
            let d = match (s, e) {
                (Some(s), Some(e)) if e <= blob.len() => &blob[s..e],
                _ => return Err(io(&bp, format!("target {i} outside the data file"))),
            };
            if let Some(h) = &t.xxh3
                && u64::from_str_radix(h, 16).ok() != Some(xxhash_rust::xxh3::xxh3_64(d))
            {
                return Err(io(&bp, format!("target {i}: xxh3 mismatch")));
            }
            data.push(d.to_vec());
        }
        Ok(Self { manifest: m, data })
    }

    pub fn image(&self, i: usize) -> Option<ImageRef<'_>> {
        let t = self.manifest.targets.get(i)?;
        Some(ImageRef::from_layout(
            t.format,
            t.aspect()?,
            &t.layout(),
            self.data.get(i)?,
        ))
    }

    /// Index of the target matching a golden target by (role, slot, aspect).
    pub fn find(&self, g: &GoldenTarget) -> Option<usize> {
        self.manifest.targets.iter().position(|t| {
            t.role() == Some(g.role)
                && t.aspect() == Some(g.aspect)
                && (t.slot == g.slot || g.role != Role::Color)
        })
    }
}

/// Verdict for one golden target.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum TargetVerdict {
    /// Within tolerance (`identical` when byte-equal).
    Match {
        identical: bool,
    },
    Differs,
    /// PSVI produced no image for this target.
    NotRendered,
    /// The golden set has no data for this target (status lost / cap / msaa ...).
    NoGolden {
        status: String,
    },
    /// Format or extent differ, or the data is malformed; not comparable.
    Incomparable {
        reason: String,
    },
}

/// Report for one golden target.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TargetReport {
    pub index: usize,
    pub role: String,
    pub slot: u32,
    pub aspect: String,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub verdict: TargetVerdict,
    pub result: Option<CompareResult>,
}

/// Overall verdict of a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum PassVerdict {
    Matched,
    Differing,
    NotRendered,
    /// No golden image to compare with (no targets, or none with data).
    NoGolden,
}

impl PassVerdict {
    pub fn name(self) -> &'static str {
        match self {
            Self::Matched => "matched",
            Self::Differing => "differing",
            Self::NotRendered => "not_rendered",
            Self::NoGolden => "no_golden",
        }
    }
}

/// Report for one pass.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PassReport {
    pub pass: u32,
    pub frame: u32,
    pub first_op: i64,
    pub last_op: i64,
    pub verdict: PassVerdict,
    pub targets: Vec<TargetReport>,
}

impl PassReport {
    /// Readable lines.
    pub fn render(&self) -> String {
        let mut s = format!(
            "pass {} (frame {}, ops {}..{}): {}\n",
            self.pass,
            self.frame,
            self.first_op,
            self.last_op,
            self.verdict.name()
        );
        for t in &self.targets {
            let what = match &t.verdict {
                TargetVerdict::Match { identical } => {
                    if *identical {
                        "identical".to_string()
                    } else {
                        t.result.as_ref().map_or("match".into(), |r| r.summary())
                    }
                }
                TargetVerdict::Differs => {
                    t.result.as_ref().map_or("differs".into(), |r| r.summary())
                }
                TargetVerdict::NotRendered => "NOT RENDERED".into(),
                TargetVerdict::NoGolden { status } => format!("no golden data ({status})"),
                TargetVerdict::Incomparable { reason } => format!("INCOMPARABLE: {reason}"),
            };
            s.push_str(&format!(
                "  target {} {}{} {} vk {} {}x{}: {what}\n",
                t.index, t.role, t.slot, t.aspect, t.format, t.width, t.height
            ));
        }
        s
    }
}

/// Tolerance choice: a fixed preset, or per format class ([`Tolerance::default_for`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum TolerancePolicy {
    #[default]
    PerClass,
    Fixed(Tolerance),
}

impl TolerancePolicy {
    pub fn for_format(&self, format: u32, aspect: Aspect) -> Tolerance {
        match self {
            Self::Fixed(t) => *t,
            Self::PerClass => texel_format(format, aspect)
                .map_or(Tolerance::Exact, |f| Tolerance::default_for(f.class)),
        }
    }
}

/// Compares PSVI's rendered targets of a pass with the golden pass. `rendered = None` means
/// the pass was not rendered at all.
pub fn pass_report(
    trace: &Trace,
    golden: &GoldenPass,
    rendered: Option<&LoadedPass>,
    policy: TolerancePolicy,
) -> PassReport {
    let mut targets = Vec::new();
    for (i, g) in golden.targets.iter().enumerate() {
        let mut rep = TargetReport {
            index: i,
            role: g.role.name().into(),
            slot: g.slot,
            aspect: g.aspect.name().into(),
            format: g.format,
            width: g.layout.width,
            height: g.layout.height,
            verdict: TargetVerdict::NotRendered,
            result: None,
        };
        let gdata = (g.status == DataStatus::Ok)
            .then(|| trace.golden_bytes(&g.data))
            .flatten();
        let Some(gdata) = gdata else {
            rep.verdict = TargetVerdict::NoGolden {
                status: g.status.name().into(),
            };
            targets.push(rep);
            continue;
        };
        let Some((lp, k)) = rendered.and_then(|lp| Some((lp, lp.find(g)?))) else {
            targets.push(rep);
            continue;
        };
        let gi = ImageRef::from_layout(g.format, g.aspect, &g.layout, gdata);
        let ours = lp.image(k);
        let tol = policy.for_format(g.format, g.aspect);
        match ours.map(|o| compare(&gi, &o, tol)) {
            Some(Ok(r)) => {
                rep.verdict = if r.within_tolerance() {
                    TargetVerdict::Match {
                        identical: r.identical(),
                    }
                } else {
                    TargetVerdict::Differs
                };
                rep.result = Some(r);
            }
            Some(Err(e)) => {
                rep.verdict = TargetVerdict::Incomparable {
                    reason: e.to_string(),
                }
            }
            None => {
                rep.verdict = TargetVerdict::Incomparable {
                    reason: "bad target description".into(),
                }
            }
        }
        targets.push(rep);
    }
    let with_data: Vec<&TargetReport> = targets
        .iter()
        .filter(|t| !matches!(t.verdict, TargetVerdict::NoGolden { .. }))
        .collect();
    let verdict = if with_data.is_empty() {
        PassVerdict::NoGolden
    } else if rendered.is_none()
        || with_data
            .iter()
            .all(|t| t.verdict == TargetVerdict::NotRendered)
    {
        PassVerdict::NotRendered
    } else if with_data
        .iter()
        .all(|t| matches!(t.verdict, TargetVerdict::Match { .. }))
    {
        PassVerdict::Matched
    } else {
        PassVerdict::Differing
    };
    PassReport {
        pass: golden.pass,
        frame: golden.frame,
        first_op: golden.first_op,
        last_op: golden.last_op,
        verdict,
        targets,
    }
}

/// Loads every `pass-NNNNN.json` in `dir`, keyed by pass number.
pub fn load_dir(dir: &Path) -> Result<std::collections::BTreeMap<u32, LoadedPass>, Error> {
    let mut out = std::collections::BTreeMap::new();
    let rd = std::fs::read_dir(dir).map_err(|e| io(dir, e))?;
    for e in rd.flatten() {
        let p = e.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with("pass-") && name.ends_with(".json") {
            let lp = LoadedPass::read(&p)?;
            out.insert(lp.manifest.pass, lp);
        }
    }
    Ok(out)
}
