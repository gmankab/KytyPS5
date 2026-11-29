//! The one safe-lane reason vocabulary (ARCHITECTURE §9, REVIEW-1 F7/S10).
//!
//! Every stage that sends an op to the safe lane, or marks it skipped, names the reason with a
//! [`SafeReason`]. No strings: detail (an error text, a register value) goes to the stage's
//! log or counters, never into the reason. Counting is by [`SafeReason::index`] into an array
//! of [`SafeReason::COUNT`] slots; [`SafeReason::name`] is the stable counter name
//! (`<stage>.<reason>`).
//!
//! Producers: scan (`Op::Unsupported`'s [`UnsupportedReason`], converted with `From`),
//! resolve, plan, compile, cache, and the submit/complete side for host-executed ops.

use crate::ops::UnsupportedReason;
use serde::{Deserialize, Serialize};

/// The stage that produced a reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ReasonStage {
    Scan,
    Resolve,
    Plan,
    Compile,
    Cache,
    Exec,
}

impl ReasonStage {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Scan => "scan",
            Self::Resolve => "resolve",
            Self::Plan => "plan",
            Self::Compile => "compile",
            Self::Cache => "cache",
            Self::Exec => "exec",
        }
    }
}

macro_rules! reasons {
    ($($name:ident = $stage:ident, $text:literal, $doc:literal;)*) => {
        /// Why an op runs in the safe lane or is skipped (one enum for every stage).
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
        #[repr(u8)]
        pub enum SafeReason { $(#[doc = $doc] $name,)* }

        impl SafeReason {
            /// Every reason, in index order.
            pub const ALL: &'static [SafeReason] = &[$(SafeReason::$name,)*];
            /// Number of reasons (= counter slots).
            pub const COUNT: usize = Self::ALL.len();

            /// Dense index for counter arrays (`0..COUNT`).
            pub const fn index(self) -> usize {
                self as usize
            }

            pub fn from_index(i: usize) -> Option<SafeReason> {
                Self::ALL.get(i).copied()
            }

            /// The stage that produces this reason.
            pub const fn stage(self) -> ReasonStage {
                match self { $(SafeReason::$name => ReasonStage::$stage,)* }
            }

            /// Stable counter name, `<stage>.<reason>`.
            pub const fn name(self) -> &'static str {
                match self { $(SafeReason::$name => $text,)* }
            }
        }
    };
}

reasons! {
    // Scan (mirrors `UnsupportedReason`; raw packet ranges for the safe lane).
    CondExec = Scan, "scan.cond_exec", "COND_EXEC: the predicate is evaluated by the GPU.";
    SetPredication = Scan, "scan.set_predication", "SET_PREDICATION.";
    Predicated = Scan, "scan.predicated", "A packet with the predicate bit set.";
    IbCall = Scan, "scan.ib_call", "INDIRECT_BUFFER in call mode.";
    Branch = Scan, "scan.branch", "The 14-dword branch form.";
    MultiDraw = Scan, "scan.multi_draw", "A multi-draw packet.";
    CopyData = Scan, "scan.copy_data", "COPY_DATA (not yet a first-class memory-write op in the scan output).";
    MemSemaphore = Scan, "scan.mem_semaphore", "MEM_SEMAPHORE.";
    GetLodStats = Scan, "scan.get_lod_stats", "GET_LOD_STATS.";
    Pssr = Scan, "scan.pssr", "The PSSR packet.";
    UnknownOpcode = Scan, "scan.unknown_opcode", "An opcode the decoder does not know.";
    Malformed = Scan, "scan.malformed", "A known opcode with an invalid length.";
    DecodeError = Scan, "scan.decode_error", "The stream did not decode.";
    MemoryFault = Scan, "scan.memory_fault", "Command or table memory was unreadable.";
    RegisterOutOfRange = Scan, "scan.register_out_of_range", "A register write outside the modelled files.";
    Budget = Scan, "scan.budget", "A walk budget was exceeded.";
    SuspendedInCall = Scan, "scan.suspended_in_call", "A REWIND inside a called buffer.";
    // Resolve.
    DeriveFailed = Resolve, "resolve.derive_failed", "Register state could not be decoded into a program key / bindings.";
    NoProgram = Resolve, "resolve.no_program", "No shader program is registered at the bound code address.";
    WalkFailed = Resolve, "resolve.walk_failed", "The resource walk of a stage failed.";
    ResolveMemoryFault = Resolve, "resolve.memory_fault", "Guest memory a binding needs was unreadable.";
    TargetUnsupported = Resolve, "resolve.target_unsupported", "A render target's format or layout has no host mapping.";
    IndirectArgsUnchecked = Resolve, "resolve.indirect_args_unchecked", "Indirect arguments could not be bounds-checked.";
    // Plan.
    UnknownAccess = Plan, "plan.unknown_access", "The access set is not known: wildcard read and write.";
    InvalidAccess = Plan, "plan.invalid_access", "An access was malformed (skipped; the op runs between full barriers).";
    InvalidTarget = Plan, "plan.invalid_target", "The target set was malformed: the draw is dropped.";
    ImplicitFeedback = Plan, "plan.implicit_feedback", "The draw samples or writes its own attachment without the feedback flag.";
    // Compile.
    TranslateFailed = Compile, "compile.translate_failed", "The shader translator failed.";
    ModuleMissing = Compile, "compile.module_missing", "No module for the variant and none can be built now.";
    LayoutUnsupported = Compile, "compile.layout_unsupported", "The pipeline layout cannot be built.";
    PipelineKeyInvalid = Compile, "compile.pipeline_key_invalid", "Key inputs cannot form a pipeline key.";
    DriverFailed = Compile, "compile.driver_failed", "The driver failed to create the pipeline.";
    CompilePending = Compile, "compile.pending", "First-seen policy 'skip until ready': the pipeline is not ready.";
    CompileShutdown = Compile, "compile.shutdown", "The compile service shut down.";
    // Cache.
    FormatUnsupported = Cache, "cache.format_unsupported", "Texture format without a host mapping.";
    TilingUnsupported = Cache, "cache.tiling_unsupported", "Tile mode without a detiler.";
    RangeUnsupported = Cache, "cache.range_unsupported", "A buffer range outside what the cache can map.";
    CacheBudget = Cache, "cache.budget", "The cache budget does not fit the resource.";
    CacheDevice = Cache, "cache.device", "A device error while creating the resource.";
    // Exec (submit / complete).
    MemWriteUnsupported = Exec, "exec.mem_write_unsupported", "A command-stream memory write with an unsupported source or destination.";
    WaitUnsupported = Exec, "exec.wait_unsupported", "A GPU wait the general path cannot express.";
    UnsupportedRange = Exec, "exec.unsupported_range", "A raw packet range (scan Unsupported) reached the executor.";
    // Resolve (appended: indices of earlier reasons stay stable).
    WalkReadsGpuMemory = Resolve, "resolve.walk_reads_gpu_memory", "The resource walk read guest memory an earlier GPU op writes: bindings and module selection are not known before the producer completed (resolve sets `ShaderWork::gpu_dependent`; consumers that run translated shaders refuse with this reason).";
    SelfCheckFailed = Resolve, "resolve.self_check_failed", "The selected module's expectations (stage, resource counts, mesh launch, stage linkage) do not fit the draw.";
}

impl From<UnsupportedReason> for SafeReason {
    fn from(r: UnsupportedReason) -> Self {
        use UnsupportedReason as U;
        match r {
            U::CondExec => Self::CondExec,
            U::SetPredication => Self::SetPredication,
            U::Predicated => Self::Predicated,
            U::IbCall => Self::IbCall,
            U::Branch => Self::Branch,
            U::MultiDraw => Self::MultiDraw,
            U::CopyData => Self::CopyData,
            U::MemSemaphore => Self::MemSemaphore,
            U::GetLodStats => Self::GetLodStats,
            U::Pssr => Self::Pssr,
            U::UnknownOpcode => Self::UnknownOpcode,
            U::Malformed => Self::Malformed,
            U::DecodeError => Self::DecodeError,
            U::MemoryFault => Self::MemoryFault,
            U::RegisterOutOfRange => Self::RegisterOutOfRange,
            U::Budget => Self::Budget,
            U::SuspendedInCall => Self::SuspendedInCall,
        }
    }
}

/// Per-reason counters (one slot per [`SafeReason`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReasonCounts(pub Vec<u64>);

impl Default for ReasonCounts {
    fn default() -> Self {
        Self(vec![0; SafeReason::COUNT])
    }
}

impl ReasonCounts {
    #[inline]
    pub fn add(&mut self, r: SafeReason, n: u64) {
        if self.0.len() < SafeReason::COUNT {
            self.0.resize(SafeReason::COUNT, 0);
        }
        self.0[r.index()] += n;
    }

    pub fn get(&self, r: SafeReason) -> u64 {
        self.0.get(r.index()).copied().unwrap_or(0)
    }

    pub fn total(&self) -> u64 {
        self.0.iter().sum()
    }

    /// Non-zero counters as (name, value), in index order.
    pub fn entries(&self) -> Vec<(&'static str, u64)> {
        SafeReason::ALL
            .iter()
            .filter(|r| self.get(**r) != 0)
            .map(|r| (r.name(), self.get(*r)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_indices_and_names() {
        for (i, r) in SafeReason::ALL.iter().enumerate() {
            assert_eq!(r.index(), i);
            assert_eq!(SafeReason::from_index(i), Some(*r));
            assert!(r.name().starts_with(r.stage().name()));
        }
        let mut names: Vec<_> = SafeReason::ALL.iter().map(|r| r.name()).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), SafeReason::COUNT);
    }

    #[test]
    fn every_scan_reason_converts() {
        for u in UnsupportedReason::ALL {
            let s = SafeReason::from(u);
            assert_eq!(s.stage(), ReasonStage::Scan);
        }
        let mut c = ReasonCounts::default();
        c.add(SafeReason::UnknownAccess, 2);
        c.add(SafeReason::Budget, 1);
        assert_eq!(c.total(), 3);
        assert_eq!(
            c.entries(),
            vec![("scan.budget", 1), ("plan.unknown_access", 2)]
        );
    }
}
