//! Offline-only shortcuts as a plug-in: the offline replay implements [`Assist`]; the live
//! configuration uses [`NoAssist`], so none of it exists there.
//!
//! | Shortcut | Offline (replay) | Live |
//! |---|---|---|
//! | late memory: GPU-dependent walks re-resolved over frame-end memory | the host's resolve input did it; [`Assist::late_memory`] vouches, so `gpu_dependent` ops are rendered | refused (`GpuDependentPolicy::Refuse`) |
//! | oracle check: modules equal the reference's (GPU rule 1) | [`Assist::check`] refuses mismatches | absent |
//! | harness pass semantics: a pass with a refused op is not rendered, its targets get golden end images | [`Assist::atomic_groups`], [`Assist::skipped_group`] | absent (per-op refusal + taint) |
//!
//! [`super::Renderer::push_group`] applies them around the shared per-op path.

use super::OpIn;

/// A render target the host names (address, extent, attachment view / depth format, colour).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetDecl {
    pub address: u64,
    pub width: u32,
    pub height: u32,
    pub format: ash::vk::Format,
    pub color: bool,
}

/// Offline-only shortcuts (see the module docs).
pub trait Assist {
    /// Checks an op before it is lowered (oracle: module equality with the reference);
    /// `Some(why)` refuses it (its writes taint later readers).
    fn check(&self, _op: &OpIn<'_>) -> Option<String> {
        None
    }
    /// The host's resolve input re-resolved GPU-dependent walks over late memory and checked
    /// their modules: such ops may be rendered.
    fn late_memory(&self) -> bool {
        false
    }
    /// A group (golden pass) with a refused op is not rendered at all.
    fn atomic_groups(&self) -> bool {
        false
    }
    /// Contents for the targets of a group that was not rendered: (target, aspect bit, bytes).
    fn skipped_group(&self, _group: u64) -> Vec<(TargetDecl, u8, Vec<u8>)> {
        Vec::new()
    }
}

/// The live configuration: no shortcut.
pub struct NoAssist;
impl Assist for NoAssist {}

/// What [`super::Renderer::push_group`] did with a group.
#[derive(Clone, Debug, Default)]
pub struct GroupOutcome {
    pub ops: u32,
    pub refused: u32,
    /// The first refusal (`op tag: why`).
    pub first: Option<String>,
    /// The group was dropped as a whole (atomic groups).
    pub skipped: bool,
    /// Refusals by the assist's check.
    pub checks_failed: u32,
}
