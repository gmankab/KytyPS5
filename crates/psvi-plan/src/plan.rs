//! Output of the PLAN stage.
//!
//! A plan is a list of nodes in op order. Each node covers a contiguous op range and is one of:
//! a render pass (dynamic rendering: attachments with layout and load/store ops), a group of
//! compute/transfer work, a present, or an empty node holding only sync ops. Barriers are
//! attached to nodes (`pre`, and `post` for safe-lane nodes) and are complete: a node can be
//! recorded on any worker without looking at its neighbours. Batches say where the stream is
//! cut into separate submissions and which labels are signalled when each one completes.

pub use psvi_ir::plan::output::*;
