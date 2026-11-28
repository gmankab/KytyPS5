//! The crate's error type.

/// Errors of the reorder buffer, the label table and the completion loop.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SyncError {
    /// A sequence number below the next one to be taken was inserted.
    #[error("sequence number {seq} is already consumed (next is {next})")]
    StaleSequence { seq: u64, next: u64 },
    /// A sequence number was inserted twice.
    #[error("sequence number {seq} was inserted twice")]
    DuplicateSequence { seq: u64 },
    /// The structure was closed.
    #[error("closed")]
    Closed,
    /// Label writes must be scheduled with non-decreasing completion values.
    #[error("completion value {value} is below the previously scheduled {previous}")]
    CompletionNotMonotonic { value: u64, previous: u64 },
    /// A label write would move a label backwards (wrap-aware 56-bit compare).
    #[error("label {address:#x}: value {value:#x} is not >= previously scheduled {previous:#x}")]
    LabelNotMonotonic {
        address: u64,
        value: u64,
        previous: u64,
    },
    /// The completion source failed (for example a lost device). All waiters are woken with this.
    #[error("completion source failed: {0}")]
    SourceFailed(String),
    /// A bounded wait timed out.
    #[error("timed out")]
    TimedOut,
}
