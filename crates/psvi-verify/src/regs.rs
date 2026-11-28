//! Register-state level: the scan over a trace compared op by op with the oracle dump
//! (psvi-scan's verifier), reduced to what the first-divergence search needs.

use crate::Error;
use psvi_pm4::{CommandMemory, MemFault};
use psvi_scan::ScanConfig;
use psvi_scan::verify::{OracleDump, VerifyReport, verify_events};
use psvi_trace::{Trace, TraceMemory};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Guest memory of a trace as of one event, for the PM4 walker.
pub struct TraceCommandMemory<'t>(pub TraceMemory<'t>);

impl CommandMemory for TraceCommandMemory<'_> {
    fn read_dwords(&self, addr: u64, out: &mut [u32]) -> Result<(), MemFault> {
        let len = out.len().checked_mul(4).ok_or(MemFault { addr })?;
        let bytes = self
            .0
            .view(addr, len)
            .map_err(|e| MemFault { addr: e.addr })?;
        for (d, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
            *d = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        Ok(())
    }
}

/// One differing register at the first mismatching op.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegisterDiff {
    /// `cx`, `sh` or `uc`.
    pub space: String,
    /// Offset in the space (dword register number minus the space base).
    pub offset: u32,
    pub before: Option<u32>,
    pub scan: Option<u32>,
    pub oracle: Option<u32>,
}

/// Result of the register level.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegisterFinding {
    pub ops_compared: u64,
    pub op_mismatches: u64,
    pub segment_mismatches: u64,
    pub oracle_ops_unmatched: u64,
    /// Oracle ordinal of the first op whose register hashes differ.
    pub first_op: Option<u64>,
    /// Register spaces whose hashes differ there.
    pub spaces: Vec<String>,
    pub diff: Vec<RegisterDiff>,
    /// psvi-scan's readable report.
    pub text: String,
}

impl RegisterFinding {
    pub fn ok(&self) -> bool {
        self.op_mismatches == 0 && self.segment_mismatches == 0 && self.oracle_ops_unmatched == 0
    }

    pub fn from_report(r: &VerifyReport) -> Self {
        let space = |s: psvi_pm4::RegSpace| match s {
            psvi_pm4::RegSpace::Context => "cx",
            psvi_pm4::RegSpace::Sh => "sh",
            psvi_pm4::RegSpace::Uconfig => "uc",
        };
        let (first_op, spaces, diff) = match &r.first_op {
            Some(m) => (
                Some(m.oracle_ordinal),
                m.spaces.iter().map(|s| s.to_string()).collect(),
                m.diff
                    .iter()
                    .map(|d| RegisterDiff {
                        space: space(d.space).into(),
                        offset: d.offset,
                        before: d.before,
                        scan: d.scan,
                        oracle: d.oracle,
                    })
                    .collect(),
            ),
            None => (None, Vec::new(), Vec::new()),
        };
        Self {
            ops_compared: r.ops_compared,
            op_mismatches: r.op_mismatches,
            segment_mismatches: r.segment_mismatches,
            oracle_ops_unmatched: r.oracle_ops_unmatched,
            first_op,
            spaces,
            diff,
            text: r.render(),
        }
    }
}

/// Runs the scan over every frame of `trace` and compares it with the oracle dump in
/// `oracle_dir` (register hashes at every op and boundary, readable diff of the first
/// mismatch).
pub fn verify_trace_registers(
    trace: &Trace,
    oracle_dir: &Path,
) -> Result<(RegisterFinding, VerifyReport), Error> {
    let oracle =
        OracleDump::open(oracle_dir).map_err(|e| Error::Invalid(format!("oracle: {e}")))?;
    let (first, end) = match (trace.frames().first(), trace.frames().last()) {
        (Some(a), Some(b)) => (a.first_seq, b.end_seq),
        _ => (0, trace.num_events()),
    };
    let events: Vec<psvi_host::IntakeEvent> = (first..end)
        .filter_map(|s| trace.event(s))
        .map(|e| psvi_host::intake_event(&e))
        .collect();
    let rep = verify_events(
        &events,
        |ev| TraceCommandMemory(trace.memory_at(ev.seq)),
        oracle,
        &ScanConfig::default(),
    )
    .map_err(|e| Error::Invalid(format!("scan: {e}")))?;
    Ok((RegisterFinding::from_report(&rep), rep))
}

/// Oracle op ordinal -> scan op identity ([`psvi_ir::OpId`]: segment, op index, queue, frame).
/// Built by running the scan over the trace and pairing the n-th draw / dispatch of each scan
/// queue with the n-th oracle op of the matching oracle queue (queues paired in order of first
/// appearance, the same pairing the register verifier uses).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OpIdMap {
    by_ordinal: Vec<Option<psvi_ir::OpId>>,
}

impl OpIdMap {
    /// From the scan ops per queue (draws / dispatches in order) and the oracle ops' queues
    /// (index = ordinal).
    pub fn pair(scan: &[(u32, Vec<psvi_ir::OpId>)], oracle_queues: &[u32]) -> Self {
        let mut oq_order: Vec<u32> = Vec::new();
        for &q in oracle_queues {
            if !oq_order.contains(&q) {
                oq_order.push(q);
            }
        }
        let mut next: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        let by_ordinal = oracle_queues
            .iter()
            .map(|q| {
                let k = oq_order.iter().position(|x| x == q)?;
                let (_, ids) = scan.get(k)?;
                let n = next.entry(*q).or_default();
                let id = ids.get(*n).copied();
                *n += 1;
                id
            })
            .collect();
        Self { by_ordinal }
    }

    pub fn get(&self, ordinal: u64) -> Option<psvi_ir::OpId> {
        self.by_ordinal
            .get(usize::try_from(ordinal).ok()?)
            .copied()
            .flatten()
    }

    pub fn len(&self) -> usize {
        self.by_ordinal.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_ordinal.is_empty()
    }
}

/// Runs the scan over `trace` and pairs its draw / dispatch op ids with the oracle's ops.
pub fn op_id_map(trace: &Trace, oracle_dir: &Path) -> Result<OpIdMap, Error> {
    let oracle =
        psvi_oracle::OracleDump::open(oracle_dir).map_err(|e| Error::Invalid(e.to_string()))?;
    let cfg = ScanConfig {
        hash_segments: false,
        self_containment: false,
        ..ScanConfig::default()
    };
    let mut scanner = psvi_scan::Scanner::new(cfg);
    let mut per_queue: Vec<(u32, Vec<psvi_ir::OpId>)> = Vec::new();
    let (first, end) = match (trace.frames().first(), trace.frames().last()) {
        (Some(a), Some(b)) => (a.first_seq, b.end_seq),
        _ => (0, trace.num_events()),
    };
    for s in first..end {
        let Some(e) = trace.event(s) else { continue };
        let ev = psvi_host::intake_event(&e);
        let mem = TraceCommandMemory(trace.memory_at(ev.seq));
        scanner
            .on_event(&ev, &mem, &mut |out: &psvi_ir::SegmentOutput| {
                let q = out.segment.queue;
                let k = match per_queue.iter().position(|(x, _)| *x == q) {
                    Some(k) => k,
                    None => {
                        per_queue.push((q, Vec::new()));
                        per_queue.len() - 1
                    }
                };
                for (id, op) in out.op_ids().zip(&out.ops) {
                    if matches!(op, psvi_ir::Op::Draw(_) | psvi_ir::Op::Dispatch(_)) {
                        per_queue[k].1.push(id);
                    }
                }
            })
            .map_err(|e| Error::Invalid(format!("scan: {e}")))?;
    }
    let queues: Vec<u32> = oracle.ops.iter().map(|o| o.queue).collect();
    Ok(OpIdMap::pair(&per_queue, &queues))
}
