//! GPU completion glue (feature `gpu`): the label table of `psvi-sync` (a stage crate) driven
//! by the queue timeline of `psvi-vk` (a platform crate). It lives here, in the assembly layer,
//! so that neither of the two depends on the other (ARCHITECTURE §4.4 rule 1).

use psvi_sync::{CompletionSource, LabelTable, LabelWrite, SyncError};
use psvi_vk::{Batch, SubmitQueue, Timeline, VkError};
use std::sync::Arc;

/// A queue timeline as the label table's completion source.
#[derive(Clone)]
pub struct TimelineCompletion(pub Arc<Timeline>);

impl CompletionSource for TimelineCompletion {
    type Error = VkError;
    fn completed(&self) -> Result<u64, VkError> {
        self.0.completed()
    }
    fn wait_for(&self, value: u64) -> Result<u64, VkError> {
        self.0.wait(value, None)
    }
}

/// Submits `batch` and schedules `labels` against the returned timeline value, so the label
/// table only ever waits for values that were really submitted.
pub fn submit_with_labels(
    queue: &SubmitQueue,
    batch: Batch,
    labels: &[LabelWrite],
    table: &LabelTable,
) -> Result<u64, VkError> {
    let v = queue.submit(batch)?;
    for l in labels {
        table
            .schedule(v, *l)
            .map_err(|e| VkError::Misuse(sync_err(&e)))?;
    }
    Ok(v)
}

fn sync_err(e: &SyncError) -> &'static str {
    match e {
        SyncError::Closed => "label table closed",
        SyncError::LabelNotMonotonic { .. } => "label value moves backwards",
        SyncError::CompletionNotMonotonic { .. } => "completion value moves backwards",
        _ => "label table error",
    }
}
