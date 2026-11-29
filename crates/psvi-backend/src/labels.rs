//! Label hand-off from the plan to `psvi-sync`'s label table (REVIEW-1 S5): a plan batch lists
//! its label ops (indices into the plan input); the op metadata carries the guest address,
//! value and width ([`PlanInput::label_of`]); submit schedules them against the timeline value
//! of the batch's submission, and the complete stage writes them in order.
//!
//! Memory writes ([`HostAction::MemWrite`]) ride in the same batch slots; they are returned
//! separately for the complete stage, which performs them in op order.

use psvi_ir::plan::input::{HostAction, PlanInput};
use psvi_ir::plan::output::{Batch, Plan};
use psvi_ir::resolved::{LabelTarget, MemWrite};
use psvi_sync::{LabelTable, SyncError};

/// Host actions of one batch, in op order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BatchActions {
    pub labels: Vec<LabelTarget>,
    pub mem_writes: Vec<MemWrite>,
    /// Label ops of the batch without an address (metadata missing): counted, not written.
    pub unaddressed: u32,
}

/// The host actions of `batch`.
pub fn batch_actions(input: &PlanInput, plan: &Plan, batch: &Batch) -> BatchActions {
    let mut a = BatchActions::default();
    let s = batch.labels_start as usize;
    let ops = plan
        .labels
        .get(s..s + batch.labels_len as usize)
        .unwrap_or(&[]);
    for &op in ops {
        match input.meta(op as usize).map(|m| m.host) {
            Some(HostAction::Label(l)) => a.labels.push(l),
            Some(HostAction::MemWrite(m)) => a.mem_writes.push(m),
            _ => a.unaddressed += 1,
        }
    }
    a
}

/// Label writes per batch (batch index, writes), for every batch of the plan.
pub fn batch_label_writes(input: &PlanInput, plan: &Plan) -> Vec<(usize, Vec<LabelTarget>)> {
    plan.batches
        .iter()
        .enumerate()
        .map(|(i, b)| (i, batch_actions(input, plan, b).labels))
        .collect()
}

/// Schedules the labels of `batch` against `completion` (the timeline value its submission
/// signals). Returns the batch's host actions (memory writes for the complete stage).
pub fn schedule_batch(
    table: &LabelTable,
    completion: u64,
    input: &PlanInput,
    plan: &Plan,
    batch: &Batch,
) -> Result<BatchActions, SyncError> {
    let a = batch_actions(input, plan, batch);
    for w in &a.labels {
        table.schedule_label(completion, *w)?;
    }
    Ok(a)
}
