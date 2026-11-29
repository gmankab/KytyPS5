//! Cause tables for one planned frame: every node boundary and every barrier command,
//! classified from the planner's diagnostics (`psvi_plan::explain`).

use psvi_ir::plan::input::{OpKind, PlanInput, SyncKind, Usage, access, stage};
use psvi_ir::plan::output::{NodeKind, Plan};
use psvi_plan::explain::{Boundary, Explain, Hazard, HazardKind};
use std::collections::BTreeMap;

/// The title's own structure of a frame (what its command stream asks for).
#[derive(Clone, Debug, Default)]
pub struct TitleStructure {
    /// Draws whose target set differs from the previous draw's.
    pub target_changes: u32,
    pub drains: u32,
    pub cache_actions: u32,
    pub partial_flushes: u32,
    pub pfp_syncs: u32,
    pub waits: u32,
    pub labels: u32,
    /// Distinct title barrier groups (consecutive sync packets count once) between GPU ops.
    pub barrier_groups: u32,
}

/// Cause tables of one frame.
#[derive(Clone, Debug, Default)]
pub struct FrameExplain {
    pub title: TitleStructure,
    /// Node boundaries by cause.
    pub boundaries: BTreeMap<String, u32>,
    /// Barrier commands by their primary cause (one per command).
    pub barriers: BTreeMap<String, u32>,
    /// Barrier contributions by cause (a command can have several).
    pub parts: BTreeMap<String, u32>,
    /// Hazard boundaries with a title barrier packet inside the closed node (the title also
    /// orders there) versus none.
    pub hazard_with_title_barrier: u32,
    pub hazard_without_title_barrier: u32,
    /// The largest buffer ranges behind hazard boundaries (bytes, count).
    pub hazard_range_sizes: BTreeMap<u64, u32>,
    /// Guest-memory write accesses by size (power-of-two bucket, count), and the largest
    /// (bytes, address, op index).
    pub write_sizes: BTreeMap<u64, u32>,
    pub largest_writes: Vec<(u64, u64, u32)>,
}

fn stages(m: u16) -> String {
    let names = [
        (stage::DRAW_INDIRECT, "ind"),
        (stage::VERTEX_INPUT, "vin"),
        (stage::PRE_RASTER, "vs"),
        (stage::FRAGMENT, "fs"),
        (stage::EARLY_TESTS | stage::LATE_TESTS, "ds"),
        (stage::COLOR_OUTPUT, "rt"),
        (stage::COMPUTE, "cs"),
        (stage::TRANSFER, "xfer"),
        (stage::PRESENT, "present"),
    ];
    let v: Vec<&str> = names
        .iter()
        .filter(|(b, _)| m & b != 0)
        .map(|(_, n)| *n)
        .collect();
    if v.is_empty() {
        "-".into()
    } else {
        v.join("+")
    }
}

fn src_kind(acc: u16) -> &'static str {
    if acc & access::COLOR_WRITE != 0 {
        "color-write"
    } else if acc & access::DS_WRITE != 0 {
        "depth-write"
    } else if acc & access::STORAGE_WRITE != 0 {
        "storage-write"
    } else if acc & access::TRANSFER_WRITE != 0 {
        "transfer-write"
    } else {
        "read"
    }
}

fn usage(u: Usage) -> &'static str {
    match u {
        Usage::Vertex => "vertex",
        Usage::Index => "index",
        Usage::Indirect => "indirect",
        Usage::Uniform => "uniform",
        Usage::Storage => "storage",
        Usage::Sampled => "sampled",
        Usage::TransferSrc => "xfer-src",
        Usage::TransferDst => "xfer-dst",
        Usage::Present => "present",
    }
}

fn hazard_class(h: &Hazard, transition: bool) -> String {
    let what = if h.image { "img" } else { "buf" };
    let k = match h.kind {
        HazardKind::Raw => "RAW",
        HazardKind::War => "WAR",
        HazardKind::Waw => "WAW",
        HazardKind::Layout => "layout",
        HazardKind::HeapWar => "heap-WAR",
    };
    let t = if transition { " (transition)" } else { "" };
    let src = if h.kind == HazardKind::War || h.kind == HazardKind::HeapWar {
        "read".to_string()
    } else {
        src_kind(h.src_access).to_string()
    };
    format!(
        "{what} {k}{t}: {} {src} -> {} {}",
        stages(h.src_stage),
        stages(h.dst_stage),
        usage(h.dst_usage)
    )
}

fn op_class(k: Option<OpKind>) -> &'static str {
    match k {
        Some(OpKind::Draw { .. }) => "draw",
        Some(OpKind::Dispatch { .. }) => "dispatch",
        Some(OpKind::Clear { .. }) => "clear",
        Some(OpKind::Copy) => "copy",
        Some(OpKind::Present) => "present",
        Some(OpKind::Sync(_)) => "sync",
        Some(OpKind::Define { .. }) => "define",
        Some(OpKind::Retire { .. }) => "retire",
        None => "-",
    }
}

fn node_class(k: NodeKind) -> &'static str {
    match k {
        NodeKind::Pass => "pass",
        NodeKind::Group => "group",
        NodeKind::Present => "present",
        NodeKind::Empty => "empty",
    }
}

/// The title's structure of a frame's plan input.
pub fn title_structure(input: &PlanInput) -> TitleStructure {
    let mut t = TitleStructure::default();
    let mut last_target = None;
    let mut in_group = false;
    for op in &input.ops {
        match op.kind {
            OpKind::Draw { target, .. } => {
                let ts = input.targets.get(target as usize);
                if last_target.is_some() && last_target != ts {
                    t.target_changes += 1;
                }
                last_target = ts;
                in_group = false;
            }
            OpKind::Sync(k) => {
                match k {
                    SyncKind::Drain { .. } => t.drains += 1,
                    SyncKind::CacheAction { .. } => t.cache_actions += 1,
                    SyncKind::PartialFlush { .. } => t.partial_flushes += 1,
                    SyncKind::PfpSync => t.pfp_syncs += 1,
                    SyncKind::Wait { .. } => t.waits += 1,
                    SyncKind::Label { .. } => t.labels += 1,
                }
                if k.is_title_barrier() && !in_group {
                    t.barrier_groups += 1;
                    in_group = true;
                }
            }
            OpKind::Define { .. } | OpKind::Retire { .. } => {}
            _ => in_group = false,
        }
    }
    t
}

/// Classifies a frame's diagnostics.
pub fn classify(input: &PlanInput, plan: &Plan, e: &Explain) -> FrameExplain {
    let mut f = FrameExplain {
        title: title_structure(input),
        ..Default::default()
    };
    for (oi, op) in input.ops.iter().enumerate() {
        for a in input.op_accesses(op) {
            if let (true, psvi_ir::plan::input::Range::Buffer { offset, len }) =
                (a.kind.writes(), a.range)
            {
                *f.write_sizes.entry(len.next_power_of_two()).or_default() += 1;
                f.largest_writes.push((len, offset, oi as u32));
            }
        }
    }
    f.largest_writes.sort_by_key(|w| std::cmp::Reverse(w.0));
    f.largest_writes.truncate(8);
    // Title barrier packets per op prefix.
    let mut hints = Vec::with_capacity(input.ops.len() + 1);
    hints.push(0u32);
    for op in &input.ops {
        let h = matches!(op.kind, OpKind::Sync(k) if k.is_title_barrier());
        hints.push(hints.last().copied().unwrap_or(0) + u32::from(h));
    }
    for s in &e.splits {
        let key = match s.boundary {
            Boundary::Hazard => {
                let h = s.hazard.unwrap_or(Hazard {
                    kind: HazardKind::Raw,
                    res: 0,
                    image: false,
                    lo: 0,
                    hi: 0,
                    src_stage: 0,
                    src_access: 0,
                    dst_stage: 0,
                    dst_access: 0,
                    dst_usage: Usage::Storage,
                });
                // The closed node: the last node pushed before this split ends at the op.
                let start = plan
                    .nodes
                    .iter()
                    .rev()
                    .find(|n| n.ops_end <= s.op + 1)
                    .map_or(0, |n| n.ops_start);
                let hs = hints.get(start as usize).copied().unwrap_or(0);
                let he = hints.get(s.op as usize).copied().unwrap_or(0);
                if he > hs {
                    f.hazard_with_title_barrier += 1;
                } else {
                    f.hazard_without_title_barrier += 1;
                }
                if !h.image {
                    let len = h.hi.saturating_sub(h.lo);
                    let bucket = len.next_power_of_two();
                    *f.hazard_range_sizes.entry(bucket).or_default() += 1;
                }
                format!(
                    "hazard {} -> {}: {}",
                    node_class(s.closed),
                    op_class(s.next),
                    hazard_class(&h, false)
                )
            }
            b => format!("{b:?} {} -> {}", node_class(s.closed), op_class(s.next)),
        };
        *f.boundaries.entry(key).or_default() += 1;
    }
    // Barrier commands: one per non-empty pre/post set.
    let mut by_node: BTreeMap<u32, Vec<String>> = BTreeMap::new();
    for p in &e.parts {
        let c = if p.full {
            "full barrier".to_string()
        } else {
            hazard_class(&p.hazard, p.transition)
        };
        *f.parts.entry(c.clone()).or_default() += 1;
        by_node.entry(p.node).or_default().push(c);
    }
    for (i, n) in plan.nodes.iter().enumerate() {
        if !n.pre.is_empty() {
            let primary = by_node
                .get(&(i as u32))
                .and_then(|v| {
                    // Priority: memory dependencies over transitions (a transition alone
                    // could be folded into a pass begin).
                    v.iter()
                        .find(|c| !c.contains("transition"))
                        .or_else(|| v.first())
                        .cloned()
                })
                .unwrap_or_else(|| "unattributed".into());
            let kind = node_class(n.kind);
            *f.barriers.entry(format!("{kind}: {primary}")).or_default() += 1;
        }
        if !n.post.is_empty() {
            *f.barriers.entry("safe-lane post".into()).or_default() += 1;
        }
    }
    f
}

/// Prints the tables (largest entries first).
pub fn print(frame: u32, f: &FrameExplain, top: usize) {
    let t = &f.title;
    eprintln!(
        "frame {frame} title: target-set changes {}, drains {}, cache actions {}, partial flushes {}, pfp syncs {}, waits {}, labels {}, barrier groups {}",
        t.target_changes,
        t.drains,
        t.cache_actions,
        t.partial_flushes,
        t.pfp_syncs,
        t.waits,
        t.labels,
        t.barrier_groups
    );
    let show = |name: &str, m: &BTreeMap<String, u32>| {
        let mut v: Vec<_> = m.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1));
        let total: u32 = m.values().sum();
        eprintln!("  {name} (total {total}):");
        for (k, n) in v.iter().take(top) {
            eprintln!("    {n:6}  {k}");
        }
    };
    show("node boundaries", &f.boundaries);
    eprintln!(
        "  hazard boundaries with a title barrier in the closed node {}, without {}; buffer hazard range sizes {:?}",
        f.hazard_with_title_barrier, f.hazard_without_title_barrier, f.hazard_range_sizes
    );
    eprintln!(
        "  buffer write sizes {:?}\n  largest writes (bytes, address, op) {:x?}",
        f.write_sizes, f.largest_writes
    );
    show("barrier commands by primary cause", &f.barriers);
    show("barrier contributions", &f.parts);
}
