//! Golden-set statistics for planning bring-up: per pass its kind (as far as derivable from
//! targets and op types), draws by type, dispatches, non-executed ops, GPU-written inputs and
//! target formats; a ranking of the easiest passes and the dependency order.
//!
//! Inputs: a trace with gold sections (passes, GPU-state images, GPU-written buffer ranges)
//! and the oracle dump of the same window (`ops.bin`, `snapshots/snapshots.bin`).
//!
//! GPU-written inputs of a pass (from the oracle's per-op resource snapshots):
//! - `target_reads`: textures whose base lies in a target of an earlier pass in the window
//!   (an edge in the dependency graph; the producer's golden image can stand in for it);
//! - `gpu_state_reads`: textures inside a GPU-state image no earlier pass wrote (produced
//!   before the window; loadable from the trace's gpu-state);
//! - `gpu_buffer_reads`: buffers overlapping the GPU-written buffer ranges at the start;
//! - `compute_buffer_reads`: buffers overlapping a buffer bound to an earlier dispatch of the
//!   window (possibly written by it: the oracle records bindings, not access, so this is an
//!   upper bound);
//! - `gpu_indirect`: indirect draws / dispatches whose argument or count address lies in one
//!   of those buffer sets.
//!
//! Pass kinds (heuristic, from targets and ops): `flip`, `compute` (no targets, dispatches
//! only), `no-target`, `shadow` (depth only, D16, square >= 256 or a layer > 0), `depth-only`,
//! `g-buffer` (>= 3 colour targets at scene resolution with depth), `lighting` (float colour
//! at scene resolution), `post` (colour below scene resolution, or 10-10-10-2 / 11-11-10 at
//! scene resolution), `ui` (colour at display resolution), `misc`. Scene resolution = the most
//! common colour target extent, display resolution = the final frame's extent.

use crate::Error;
use psvi_desc::{BufferDescriptor, TextureDescriptor};
use psvi_trace::{GoldIndex, GoldenPass, ImageQuery, PassKind, Role, Trace};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

/// The op record of the oracle dump (one reader for the format: psvi-oracle).
pub type OpInfo = psvi_oracle::OpRecord;

/// Resources an op binds over all its stages.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OpResources {
    /// Texture base addresses.
    pub images: BTreeSet<u64>,
    /// Buffer ranges (start, end).
    pub buffers: BTreeSet<(u64, u64)>,
}

/// Reads the per-op resources from `snapshots/snapshots.bin`.
pub fn read_resources(oracle_dir: &Path) -> Result<HashMap<u64, OpResources>, Error> {
    let p = oracle_dir.join("snapshots/snapshots.bin");
    let b = std::fs::read(&p).map_err(|e| Error::Invalid(format!("{}: {e}", p.display())))?;
    let mut out: HashMap<u64, OpResources> = HashMap::new();
    psvi_oracle::for_each_snapshot(&b, |s| {
        let Ok(c) = s.decode_core() else { return };
        let r = out.entry(s.op).or_default();
        for d in &c.images {
            let t = TextureDescriptor::decode(&d.words, d.dword_count);
            if !t.is_null() && t.base != 0 {
                r.images.insert(t.base);
            }
        }
        for d in &c.buffers {
            let w = [d.words[0], d.words[1], d.words[2], d.words[3]];
            if let Some((a, n)) = BufferDescriptor::decode(&w).range() {
                r.buffers.insert((a, a + n));
            }
        }
    })
    .map_err(|e| Error::Invalid(e.to_string()))?;
    Ok(out)
}

/// Statistics of one golden pass.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PassStats {
    pub pass: u32,
    pub frame: u32,
    pub frame_pass: u32,
    pub first_op: i64,
    pub last_op: i64,
    pub kind: String,
    pub ops: u64,
    pub draws_direct: u64,
    pub draws_indirect: u64,
    pub dispatches_direct: u64,
    pub dispatches_indirect: u64,
    /// Ops whose oracle status is not EXECUTED, by status number.
    pub not_executed: BTreeMap<u32, u64>,
    pub target_reads: u64,
    pub gpu_state_reads: u64,
    pub gpu_buffer_reads: u64,
    pub compute_buffer_reads: u64,
    pub gpu_indirect: u64,
    /// Target formats, e.g. `c0:37:2560x1440 d:130:2560x1440`.
    pub targets: String,
    /// Hash of the golden target images (title-neutral identity).
    pub image_hash: String,
    /// The pass's targets were written by these earlier passes (their contents are loaded).
    pub loads_from: Vec<u32>,
    /// Earlier passes whose targets this pass samples.
    pub reads_from: Vec<u32>,
    /// Longest chain of in-window producers before this pass (0 = none).
    pub depth: u32,
    /// Formats are 8-bit / depth only.
    pub simple_formats: bool,
    /// Ranking score (lower = easier); passes without draws are not ranked.
    pub score: Option<u64>,
}

/// The whole statistics set.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GoldStats {
    pub scene_extent: (u32, u32),
    pub display_extent: (u32, u32),
    pub passes: Vec<PassStats>,
    /// Pass numbers, easiest first.
    pub ranking: Vec<u32>,
    /// Kind -> number of passes.
    pub kinds: BTreeMap<String, u64>,
}

fn is_simple(vk: u32) -> bool {
    matches!(
        vk,
        9 | 13 | 16 | 37 | 41 | 43 | 44 | 50 | 124 | 126 | 128 | 130
    )
}

fn is_float(vk: u32) -> bool {
    matches!(vk, 76 | 83 | 97 | 100 | 103 | 109 | 122 | 123)
}

fn classify(p: &GoldenPass, ops: &[OpInfo], scene: (u32, u32), display: (u32, u32)) -> String {
    if p.kind == PassKind::Flip {
        return "flip".into();
    }
    let colors: Vec<_> = p.targets.iter().filter(|t| t.role == Role::Color).collect();
    let depth = p.targets.iter().find(|t| t.role == Role::Depth);
    if colors.is_empty() && depth.is_none() {
        let draws = ops.iter().filter(|o| o.is_draw()).count();
        return if draws == 0 && !ops.is_empty() {
            "compute".into()
        } else {
            "no-target".into()
        };
    }
    if colors.is_empty() {
        let d = depth
            .map(|d| {
                (
                    d.format,
                    d.layout.width,
                    d.layout.height,
                    d.layout.base_layer,
                )
            })
            .unwrap_or_default();
        let shadow = matches!(d.0, 124 | 128) && ((d.1 == d.2 && d.1 >= 256) || d.3 > 0);
        return if shadow {
            "shadow".into()
        } else {
            "depth-only".into()
        };
    }
    let ext = (colors[0].layout.width, colors[0].layout.height);
    if ext == display && display != scene {
        return "ui".into();
    }
    if ext == scene {
        if colors.len() >= 3
            && depth.is_some()
            && colors.iter().filter(|c| !is_float(c.format)).count() >= 2
        {
            return "g-buffer".into();
        }
        if colors.iter().any(|c| matches!(c.format, 64 | 122)) {
            return "post".into();
        }
        if colors.iter().any(|c| matches!(c.format, 76 | 97 | 109)) {
            return "lighting".into();
        }
        return "misc".into();
    }
    if ext.0 < scene.0 && ext.1 < scene.1 && ext.0 > 1 {
        return "post".into();
    }
    "misc".into()
}

/// Computes the statistics.
pub fn gold_stats(trace: &Trace, oracle_dir: &Path) -> Result<GoldStats, Error> {
    let gold: &GoldIndex = trace.gold();
    if gold.passes().is_empty() {
        return Err(Error::Invalid("the trace has no golden passes".into()));
    }
    let opsb = std::fs::read(oracle_dir.join("ops.bin"))
        .map_err(|e| Error::Invalid(format!("ops.bin: {e}")))?;
    let ops = psvi_oracle::parse_ops(&opsb).map_err(|e| Error::Invalid(e.to_string()))?;
    let res = read_resources(oracle_dir)?;
    // Scene and display extents.
    let mut ext_count: BTreeMap<(u32, u32), u64> = BTreeMap::new();
    for p in gold.passes() {
        for t in p.targets.iter().filter(|t| t.role == Role::Color) {
            *ext_count
                .entry((t.layout.width, t.layout.height))
                .or_default() += 1;
        }
    }
    let scene = ext_count
        .iter()
        .max_by_key(|(_, n)| **n)
        .map_or((0, 0), |(e, _)| *e);
    let display = gold
        .final_target()
        .map_or((0, 0), |(_, t)| (t.layout.width, t.layout.height));
    // Guest size of a target: the GPU-state image at that address if any, else the host size.
    let target_size = |addr: u64, raw: u64| -> u64 {
        gold.lookup(addr, &ImageQuery::default())
            .iter()
            .find(|m| m.offset == 0)
            .map_or(raw, |m| gold.gpu_images()[m.index].key.size.max(raw))
    };
    // Ranges written so far: (start, end, pass).
    let mut written: Vec<(u64, u64, u32)> = Vec::new();
    let mut compute_bufs: Vec<(u64, u64)> = Vec::new();
    let mut depth_of: HashMap<u32, u32> = HashMap::new();
    let mut out = GoldStats {
        scene_extent: scene,
        display_extent: display,
        ..Default::default()
    };
    let latest_writer = |written: &[(u64, u64, u32)], a: u64| {
        written
            .iter()
            .rev()
            .find(|w| a >= w.0 && a < w.1)
            .map(|w| w.2)
    };
    let overlaps = |set: &[(u64, u64)], a: u64, b: u64| set.iter().any(|r| r.0 < b && r.1 > a);
    for p in gold.passes() {
        let r = p.ops();
        let pops: Vec<OpInfo> = ops
            .iter()
            .filter(|o| r.contains(&o.ordinal))
            .cloned()
            .collect();
        let mut s = PassStats {
            pass: p.pass,
            frame: p.frame,
            frame_pass: p.frame_pass,
            first_op: p.first_op,
            last_op: p.last_op,
            kind: classify(p, &pops, scene, display),
            ops: pops.len() as u64,
            ..Default::default()
        };
        let mut reads_from = BTreeSet::new();
        let mut img_seen = BTreeSet::new();
        let mut buf_seen = BTreeSet::new();
        // Ranges this pass's own targets cover (feedback reads are not inputs).
        let own: Vec<(u64, u64)> = p
            .targets
            .iter()
            .map(|t| {
                (
                    t.guest_address,
                    t.guest_address + target_size(t.guest_address, t.data.bytes.max(1)),
                )
            })
            .collect();
        let mut new_compute: Vec<(u64, u64)> = Vec::new();
        for o in &pops {
            match (o.is_draw(), o.is_indirect()) {
                (true, false) => s.draws_direct += 1,
                (true, true) => s.draws_indirect += 1,
                (false, false) => s.dispatches_direct += 1,
                (false, true) => s.dispatches_indirect += 1,
            }
            if o.status != 0 {
                *s.not_executed.entry(o.status).or_default() += 1;
            }
            for a in [o.indirect_args_addr, o.index_or_count_addr] {
                if o.is_indirect()
                    && a != u64::MAX
                    && a != 0
                    && (gold.overlaps_gpu_buffer(a, 16)
                        || overlaps(&compute_bufs, a, a + 16)
                        || overlaps(&new_compute, a, a + 16))
                {
                    s.gpu_indirect += 1;
                    break;
                }
            }
            let Some(rs) = res.get(&o.ordinal) else {
                continue;
            };
            for &a in &rs.images {
                if own.iter().any(|r| a >= r.0 && a < r.1) || !img_seen.insert(a) {
                    continue;
                }
                if let Some(w) = latest_writer(&written, a) {
                    s.target_reads += 1;
                    reads_from.insert(w);
                } else if !gold.lookup(a, &ImageQuery::default()).is_empty() {
                    s.gpu_state_reads += 1;
                }
            }
            for &(a, b) in &rs.buffers {
                if !buf_seen.insert((a, b)) {
                    continue;
                }
                if gold.overlaps_gpu_buffer(a, b - a) {
                    s.gpu_buffer_reads += 1;
                } else if overlaps(&compute_bufs, a, b) || overlaps(&new_compute, a, b) {
                    s.compute_buffer_reads += 1;
                }
            }
            if o.is_dispatch() {
                new_compute.extend(rs.buffers.iter().copied());
            }
        }
        let loads: BTreeSet<u32> = p
            .targets
            .iter()
            .filter_map(|t| latest_writer(&written, t.guest_address))
            .collect();
        s.loads_from = loads.into_iter().collect();
        s.reads_from = reads_from.into_iter().collect();
        s.depth = s
            .loads_from
            .iter()
            .chain(&s.reads_from)
            .map(|q| depth_of.get(q).copied().unwrap_or(0) + 1)
            .max()
            .unwrap_or(0);
        depth_of.insert(p.pass, s.depth);
        let mut tg = Vec::new();
        for t in &p.targets {
            if t.role == Role::Stencil {
                continue;
            }
            tg.push(format!(
                "{}{}:{}:{}x{}{}",
                match t.role {
                    Role::Color => "c",
                    Role::Depth => "d",
                    _ => "x",
                },
                if t.role == Role::Color {
                    t.slot.to_string()
                } else {
                    String::new()
                },
                if t.format == 0 {
                    "?".to_string()
                } else {
                    t.format.to_string()
                },
                t.layout.width,
                t.layout.height,
                if t.layout.base_layer > 0 {
                    format!("@L{}", t.layout.base_layer)
                } else {
                    String::new()
                }
            ));
        }
        s.targets = tg.join(" ");
        s.simple_formats = p
            .targets
            .iter()
            .filter(|t| t.role != Role::Stencil)
            .all(|t| is_simple(t.format));
        let mut hb = Vec::new();
        for t in &p.targets {
            hb.extend_from_slice(&t.data.hash.to_le_bytes());
        }
        s.image_hash = format!("{:016x}", xxhash_rust::xxh3::xxh3_64(&hb));
        let draws = s.draws_direct + s.draws_indirect;
        let has_data = p.targets.iter().any(|t| t.data.is_some());
        if p.kind == PassKind::Pass && draws > 0 && has_data {
            let ne: u64 = s.not_executed.values().sum();
            let float_pen = p
                .targets
                .iter()
                .filter(|t| t.role != Role::Stencil && !is_simple(t.format))
                .count() as u64;
            s.score = Some(
                s.draws_direct
                    + 25 * s.draws_indirect
                    + 10 * (s.dispatches_direct + s.dispatches_indirect)
                    + 400 * s.gpu_indirect
                    + 300 * s.compute_buffer_reads.min(10)
                    + 300 * s.gpu_buffer_reads.min(10)
                    + 40 * s.gpu_state_reads.min(10)
                    + 40 * s.target_reads.min(10)
                    + 200 * ne
                    + 30 * float_pen
                    + 5 * p.targets.len() as u64,
            );
        }
        // This pass's targets and dispatch buffers are written from now on.
        for (i, t) in p.targets.iter().enumerate() {
            if t.role != Role::Stencil {
                written.push((own[i].0, own[i].1, p.pass));
            }
            if t.stencil_address != 0 && t.role == Role::Stencil {
                written.push((
                    t.stencil_address,
                    t.stencil_address + t.data.bytes.max(1),
                    p.pass,
                ));
            }
        }
        compute_bufs.extend(new_compute);
        *out.kinds.entry(s.kind.clone()).or_default() += 1;
        out.passes.push(s);
    }
    let mut ranked: Vec<&PassStats> = out.passes.iter().filter(|s| s.score.is_some()).collect();
    ranked.sort_by_key(|s| (s.score, s.pass));
    out.ranking = ranked.iter().map(|s| s.pass).collect();
    Ok(out)
}

impl GoldStats {
    /// Tab-separated table, one line per pass (ordinals and hashes only).
    pub fn table(&self) -> String {
        let mut s = String::from(
            "pass\tframe\tframe_pass\tfirst_op\tlast_op\tkind\tops\tdraws_direct\tdraws_indirect\tdispatches_direct\tdispatches_indirect\tnot_executed\ttarget_reads\tgpu_state_reads\tgpu_buffer_reads\tcompute_buffer_reads\tgpu_indirect\tloads_from\treads_from\tdepth\tsimple_formats\tscore\trank\ttargets\timage_hash\n",
        );
        let rank: HashMap<u32, usize> = self
            .ranking
            .iter()
            .enumerate()
            .map(|(i, p)| (*p, i + 1))
            .collect();
        for p in &self.passes {
            let ne: Vec<String> = p
                .not_executed
                .iter()
                .map(|(k, v)| format!("{k}:{v}"))
                .collect();
            let list = |v: &[u32]| {
                if v.is_empty() {
                    "-".into()
                } else {
                    v.iter()
                        .map(|x| x.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                }
            };
            s.push_str(&format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                p.pass,
                p.frame,
                p.frame_pass,
                p.first_op,
                p.last_op,
                p.kind,
                p.ops,
                p.draws_direct,
                p.draws_indirect,
                p.dispatches_direct,
                p.dispatches_indirect,
                if ne.is_empty() { "-".into() } else { ne.join(",") },
                p.target_reads,
                p.gpu_state_reads,
                p.gpu_buffer_reads,
                p.compute_buffer_reads,
                p.gpu_indirect,
                list(&p.loads_from),
                list(&p.reads_from),
                p.depth,
                p.simple_formats,
                p.score.map_or("-".into(), |x| x.to_string()),
                rank.get(&p.pass).map_or("-".into(), |r| r.to_string()),
                p.targets,
                p.image_hash
            ));
        }
        s
    }

    /// Summary lines: kinds, top `n` of the ranking, dependency depth histogram.
    pub fn render(&self, n: usize) -> String {
        let mut s = format!(
            "scene extent {}x{}, display extent {}x{}; {} entries; kinds {:?}\n",
            self.scene_extent.0,
            self.scene_extent.1,
            self.display_extent.0,
            self.display_extent.1,
            self.passes.len(),
            self.kinds
        );
        let by: HashMap<u32, &PassStats> = self.passes.iter().map(|p| (p.pass, p)).collect();
        s.push_str("rank pass frame ops kind      draws(d/i) disp(d/i) not-exec gpu-in(rt/state/buf/comp/ind) loads reads score targets\n");
        for (i, p) in self.ranking.iter().take(n).enumerate() {
            let p = by[p];
            s.push_str(&format!(
                "{:>4} {:>4} {:>5} {:>3} {:<9} {:>4}/{:<4} {:>4}/{:<4} {:>8} {}/{}/{}/{}/{} {:?} {:?} {} {}\n",
                i + 1,
                p.pass,
                p.frame,
                p.ops,
                p.kind,
                p.draws_direct,
                p.draws_indirect,
                p.dispatches_direct,
                p.dispatches_indirect,
                p.not_executed.values().sum::<u64>(),
                p.target_reads,
                p.gpu_state_reads,
                p.gpu_buffer_reads,
                p.compute_buffer_reads,
                p.gpu_indirect,
                p.loads_from,
                p.reads_from,
                p.score.unwrap_or(0),
                p.targets
            ));
        }
        let bucket = |d: u32| match d {
            0 => "0",
            1 => "1",
            2..=4 => "2-4",
            5..=9 => "5-9",
            10..=49 => "10-49",
            _ => "50+",
        };
        let mut depth: BTreeMap<&str, u64> = BTreeMap::new();
        for p in &self.passes {
            *depth.entry(bucket(p.depth)).or_default() += 1;
        }
        let max = self.passes.iter().map(|p| p.depth).max().unwrap_or(0);
        s.push_str(&format!(
            "dependency depth (longest chain of in-window producers; loads of a target written earlier count): {depth:?}, max {max}\n"
        ));
        s
    }
}
