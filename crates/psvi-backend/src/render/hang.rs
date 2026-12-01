//! Hang diagnostics of the device half (pure formatting, no device): what the pre-submit log
//! says about a unit's guard records BEFORE the submit, and where the GPU is in a unit whose
//! wait runs late or failed (breadcrumb nodes mapped to the unit's ops, guard slots to op tags).

use super::lower::OpInfo;
use psvi_record::guard::{self, GuardJob};
use psvi_record::lower::GuardUse;

/// What a hang report names of the last submitted unit.
#[derive(Clone, Debug, Default)]
pub(crate) struct LastUnit {
    pub label: String,
    pub value: u64,
    /// Breadcrumb sequence numbers issued while recording it: `[first, end)`.
    pub crumbs: (u32, u32),
    /// Plan nodes (the breadcrumb markers): plan-input op ranges `[start, end)`.
    pub nodes: Vec<(u32, u32)>,
    /// The rendered ops (`OpInfo::op_index`: plan-input index).
    pub ops: Vec<OpInfo>,
    /// Guard records: (slot, op tag).
    pub guard_tags: Vec<(u32, u64)>,
}

/// The rendered ops of plan node `node` of `u` ("node N plan ops a..b: tag:cs:module:dims ...").
pub(crate) fn node_ops(u: &LastUnit, node: u32) -> String {
    let Some(&(s, e)) = u.nodes.get(node as usize) else {
        return format!("node {node} (not in the unit's plan)");
    };
    let ops: Vec<String> = u
        .ops
        .iter()
        .filter(|o| (s..e).contains(&o.op_index))
        .map(ToString::to_string)
        .collect();
    let shown = ops.len().min(16);
    format!(
        "node {node} plan ops {s}..{e}: {}{}",
        if ops.is_empty() {
            "no rendered op (guard, copies, sync)".to_string()
        } else {
            ops[..shown].join(" ")
        },
        if ops.len() > shown {
            format!(" (+{} more)", ops.len() - shown)
        } else {
            String::new()
        }
    )
}

/// Where the GPU is in unit `u` from the breadcrumbs (begun, ended: (sequence, node)): every
/// node ends with a full barrier before its end marker, so at most the last begun node runs.
pub(crate) fn crumb_line(u: &LastUnit, begun: (u32, u32), ended: (u32, u32)) -> String {
    let inside = |seq: u32| seq != 0 && (u.crumbs.0..u.crumbs.1).contains(&seq);
    match (inside(begun.0), inside(ended.0)) {
        (false, _) => format!(
            "breadcrumbs: no node of {} began (last begun seq {}, the unit's seqs {}..{}): the GPU \
             is still in work before its first node",
            u.label, begun.0, u.crumbs.0, u.crumbs.1
        ),
        (true, ended_inside) if !ended_inside || begun.0 != ended.0 => format!(
            "breadcrumbs: RUNNING {} | last finished: {}",
            node_ops(u, begun.1),
            if ended_inside {
                node_ops(u, ended.1)
            } else {
                "none of this unit".into()
            }
        ),
        _ => format!(
            "breadcrumbs: {} finished and nothing after it began (between nodes or at the unit's end)",
            node_ops(u, ended.1)
        ),
    }
}

/// The modules of the node of `u` the breadcrumbs show RUNNING ([`crumb_line`]'s rule), none
/// when no node of the unit runs (before its first node, between nodes, at its end).
pub(crate) fn running_modules(u: &LastUnit, begun: (u32, u32), ended: (u32, u32)) -> Vec<u64> {
    let inside = |seq: u32| seq != 0 && (u.crumbs.0..u.crumbs.1).contains(&seq);
    if !inside(begun.0) || (inside(ended.0) && begun.0 == ended.0) {
        return Vec::new();
    }
    let Some(&(s, e)) = u.nodes.get(begun.1 as usize) else {
        return Vec::new();
    };
    let mut m: Vec<u64> = u
        .ops
        .iter()
        .filter(|o| (s..e).contains(&o.op_index))
        .flat_map(|o| o.modules)
        .filter(|&m| m != 0)
        .collect();
    m.sort_unstable();
    m.dedup();
    m
}

/// One guard record of a unit for the pre-submit log: where it is, the guest words of lowering
/// time, what the guard launches from them ([`guard::predict`]), the caps.
pub(crate) fn guard_record_line(g: &GuardUse, job: &GuardJob, window_word: u32, written: bool) -> String {
    let (v, e) = guard::predict(job, g.guest_words);
    let n = (job.record_words() as usize).min(5);
    let caps = match job {
        GuardJob::Dispatch { max, max_total, .. } => format!("caps {max:?} total {max_total}"),
        GuardJob::ThreadDims { group_size, max, max_total, .. } => {
            format!("thread counts, group size {group_size:?} caps {max:?} total {max_total}")
        }
        GuardJob::Draw {
            max_count,
            max_instances,
            max_total,
            ..
        } => format!("caps count {max_count} instances {max_instances} total {max_total}"),
        GuardJob::Mesh {
            max_groups,
            max_instances,
            max_total,
            ..
        } => format!("caps groups {max_groups} instances {max_instances} total {max_total}"),
    };
    format!(
        "guard record slot {} tag {} guest {:#x} arena word {} (window +{}) guest words {:x?} -> {v:?} launch {} {:?}{}; {caps}",
        g.slot,
        g.tag,
        g.source.0,
        u64::from(job.source_word()) + u64::from(window_word),
        job.source_word(),
        &g.guest_words[..n],
        guard::launch(job, e),
        &e[..3],
        if written {
            " (an op of this unit writes the record: the guard reads GPU words)"
        } else {
            ""
        }
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit() -> LastUnit {
        let op = |tag, op_index, dims| OpInfo {
            tag,
            op_index,
            modules: [0x6ddf_e02c, 0, 0, 0],
            compute: true,
            indirect: false,
            dims,
        };
        LastUnit {
            label: "arena extent merge".into(),
            value: 9,
            crumbs: (100, 104),
            nodes: vec![(0, 1), (1, 3), (3, 4)],
            ops: vec![op(8582, 1, [245_760, 1, 1]), op(8583, 2, [16, 1, 1]), op(8586, 3, [0; 3])],
            guard_tags: vec![(0, 8586)],
        }
    }

    #[test]
    fn breadcrumbs_name_the_running_node_and_its_ops() {
        let u = unit();
        // Node 1 began (seq 102) after node 0 ended (seq 101): node 1 runs.
        let l = crumb_line(&u, (102, 1), (101, 0));
        assert!(l.contains("RUNNING node 1 plan ops 1..3: 8582:cs"), "{l}");
        assert!(l.contains("8583:cs") && l.contains("last finished: node 0"), "{l}");
        // Node 2 began and ended with the same sequence: finished.
        let l = crumb_line(&u, (103, 2), (103, 2));
        assert!(l.contains("node 2 plan ops 3..4: 8586") && l.contains("finished"), "{l}");
        // Markers of an earlier unit only: nothing of this unit began.
        let l = crumb_line(&u, (99, 5), (99, 5));
        assert!(l.contains("no node of arena extent merge began"), "{l}");
        // First node running, no end marker of this unit yet.
        let l = crumb_line(&u, (100, 0), (99, 7));
        assert!(l.contains("RUNNING node 0") && l.contains("none of this unit"), "{l}");
    }

    #[test]
    fn running_modules_are_those_of_the_running_node() {
        let mut u = unit();
        u.ops[1].modules = [0x6ddf_e02c, 0x77, 0, 0];
        assert_eq!(running_modules(&u, (102, 1), (101, 0)), vec![0x77, 0x6ddf_e02c]);
        assert!(running_modules(&u, (103, 2), (103, 2)).is_empty(), "finished");
        assert!(running_modules(&u, (99, 5), (99, 5)).is_empty(), "not begun");
        assert!(running_modules(&u, (102, 9), (101, 0)).is_empty(), "not in the plan");
    }

    #[test]
    fn record_lines_show_the_launch_from_guest_words() {
        let g = GuardUse {
            slot: 0,
            job: GuardJob::Dispatch {
                source_word: 40,
                max: [1 << 22, 65_535, 65_535],
                max_total: 1 << 22,
            },
            index_arena: None,
            source: (0x104c_37e9_90, 12),
            mesh_params: false,
            guest_words: [231, 1, 1, 0, 0],
            tag: 8586,
        };
        let job = g.job.rebased(32);
        let l = guard_record_line(&g, &job, 32, false);
        assert!(l.contains("tag 8586 guest 0x104c37e990 arena word 40 (window +8)"), "{l}");
        assert!(l.contains("[e7, 1, 1] -> Unchanged launch 231"), "{l}");
        let mut bad = g;
        bad.guest_words = [0xffff_ffff, 1, 1, 0, 0];
        let l = guard_record_line(&bad, &bad.job, 0, true);
        assert!(l.contains("Zeroed launch 0") && l.contains("GPU words"), "{l}");
    }
}
