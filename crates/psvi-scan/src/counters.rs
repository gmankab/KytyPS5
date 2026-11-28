//! Scan counters (ARCHITECTURE §12 (c)): cumulative, cheap to copy and subtract for per-frame
//! figures.

use crate::kinds;
use psvi_ir::UnsupportedReason;
use serde::{Deserialize, Serialize};

macro_rules! scalars {
    ($($name:ident => $text:literal,)*) => {
        /// Named scalar counters.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(usize)]
        pub enum C { $($name,)* }
        impl C {
            pub const ALL: &'static [C] = &[$(C::$name,)*];
            pub const fn name(self) -> &'static str {
                match self { $(C::$name => $text,)* }
            }
        }
    };
}

scalars! {
    Events => "events",
    EvSubmit => "events.submit",
    EvRelease => "events.release",
    EvComputeSubmit => "events.compute_submit",
    EvFlip => "events.flip",
    EvSuspendPoint => "events.suspend_point",
    EvShader => "events.shader_registered",
    Segments => "segments",
    SegmentsWithOps => "segments.with_draw_or_dispatch",
    SegSuspended => "segments.end.suspended",
    SegDone => "segments.end.done",
    SegError => "segments.end.error",
    EmptyResumes => "segments.empty_resume",
    SubmitsQueued => "submits.queued_behind_walk",
    ReleasesUnmatched => "releases.unmatched",
    ReleasesAlreadyWalked => "releases.already_walked",
    ReleasesMismatched => "releases.other_rewind",
    ReleasesOnFaulted => "releases.on_faulted_queue",
    Packets => "packets",
    Dwords => "dwords",
    RewindsPassed => "rewinds.passed",
    Chains => "chains",
    Draws => "ops.draw",
    DrawIndexAuto => "ops.draw.index_auto",
    DrawIndex => "ops.draw.index",
    DrawIndexOffset => "ops.draw.index_offset",
    DrawIndirect => "ops.draw.indirect",
    DrawIndexIndirect => "ops.draw.index_indirect",
    Dispatches => "ops.dispatch",
    DispatchDirect => "ops.dispatch.direct",
    DispatchIndirect => "ops.dispatch.indirect",
    LabelWrites => "ops.label_write",
    Drains => "ops.drain",
    Waits => "ops.wait_reg_mem",
    EventWrites => "ops.event_write",
    AcquireMems => "ops.acquire_mem",
    PfpSyncMes => "ops.pfp_sync_me",
    WriteDatas => "ops.write_data",
    DmaDatas => "ops.dma_data",
    Flips => "ops.flip",
    WaitFlipDones => "ops.wait_flip_done",
    QueueResets => "ops.queue_reset",
    ContextStates => "ops.context_state",
    Unsupported => "ops.unsupported",
    RegCxDirect => "regs.cx.direct",
    RegCxIndirect => "regs.cx.indirect",
    RegShDirect => "regs.sh.direct",
    RegShIndirect => "regs.sh.indirect",
    RegUcDirect => "regs.uc.direct",
    RegUcIndirect => "regs.uc.indirect",
    RegShUserData => "regs.sh.user_data",
    RegSkipped => "regs.skipped",
    RegOutOfRange => "regs.out_of_range",
    RegUcOutsideWindow => "regs.uc.outside_group_window",
    TableUses => "tables.uses",
    TableHits => "tables.cache_hits",
    TableMisses => "tables.cache_misses",
    TableContentChanges => "tables.content_changed_at_same_address",
    TableFaults => "tables.unreadable",
    TableCacheResets => "tables.cache_resets",
    TablePairs => "tables.pairs",
    GroupVersions => "state.group_versions",
    Snapshots => "state.snapshots",
    RtGroupVersions => "state.group_versions.render_targets",
    GvViewport => "state.group_versions.viewport",
    GvRaster => "state.group_versions.raster",
    GvGfxShaders => "state.group_versions.gfx_shaders",
    GvCompute => "state.group_versions.compute",
    GvMiscContext => "state.group_versions.misc_context",
    GvUconfig => "state.group_versions.uconfig",
    GvGfxPrograms => "state.group_versions.gfx_programs",
    GvPsInterface => "state.group_versions.ps_interface",
    GvComputeProgram => "state.group_versions.compute_program",
    GroupWords => "state.group_value_words",
    ReadBeforeWrite => "selfcheck.read_before_write",
    Labels => "labels.segment_eop",
    TailMismatch => "labels.tail_pattern_mismatch",
    PlaceholderLabels => "labels.placeholder_value",
    ExpectedAbsentSeen => "packets.expected_absent_seen",
    SetBaseUnusual => "packets.set_base_unusual",
}

/// Counter set.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Counters {
    pub scalars: Vec<u64>,
    /// Per packet kind ([`kinds::NAMES`]).
    pub packet_kinds: Vec<u64>,
    /// Per unsupported reason ([`UnsupportedReason::ALL`]).
    pub unsupported: Vec<u64>,
    /// Unknown opcodes seen.
    pub unknown_opcodes: Vec<u64>,
}

impl Default for Counters {
    fn default() -> Self {
        Self {
            scalars: vec![0; C::ALL.len()],
            packet_kinds: vec![0; kinds::COUNT],
            unsupported: vec![0; UnsupportedReason::ALL.len()],
            unknown_opcodes: vec![0; 256],
        }
    }
}

impl Counters {
    #[inline]
    pub fn add(&mut self, c: C, n: u64) {
        self.scalars[c as usize] += n;
    }

    #[inline]
    pub fn inc(&mut self, c: C) {
        self.scalars[c as usize] += 1;
    }

    #[inline]
    pub fn dec(&mut self, c: C) {
        self.scalars[c as usize] = self.scalars[c as usize].saturating_sub(1);
    }

    pub fn get(&self, c: C) -> u64 {
        self.scalars[c as usize]
    }

    pub fn kind(&self, name: &str) -> u64 {
        kinds::by_name(name).map_or(0, |i| self.packet_kinds[i])
    }

    pub fn reason(&self, r: UnsupportedReason) -> u64 {
        self.unsupported[r.index()]
    }

    /// `self - earlier`, element-wise (saturating).
    pub fn since(&self, earlier: &Counters) -> Counters {
        let sub =
            |a: &[u64], b: &[u64]| a.iter().zip(b).map(|(x, y)| x.saturating_sub(*y)).collect();
        Counters {
            scalars: sub(&self.scalars, &earlier.scalars),
            packet_kinds: sub(&self.packet_kinds, &earlier.packet_kinds),
            unsupported: sub(&self.unsupported, &earlier.unsupported),
            unknown_opcodes: sub(&self.unknown_opcodes, &earlier.unknown_opcodes),
        }
    }

    /// Every non-zero counter as (name, value), in a stable order.
    pub fn entries(&self) -> Vec<(String, u64)> {
        let mut v: Vec<(String, u64)> = C::ALL
            .iter()
            .filter(|c| self.get(**c) != 0)
            .map(|c| (c.name().to_string(), self.get(*c)))
            .collect();
        for (i, n) in self.packet_kinds.iter().enumerate() {
            if *n != 0 {
                v.push((format!("packet.{}", kinds::NAMES[i]), *n));
            }
        }
        for (i, n) in self.unsupported.iter().enumerate() {
            if *n != 0 {
                v.push((format!("unsupported.{:?}", UnsupportedReason::ALL[i]), *n));
            }
        }
        for (i, n) in self.unknown_opcodes.iter().enumerate() {
            if *n != 0 {
                v.push((format!("unknown_opcode.{i:#04x}"), *n));
            }
        }
        v
    }
}
