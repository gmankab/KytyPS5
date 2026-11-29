//! Operations in stream order: draws, dispatches and every sync-relevant packet.

use crate::state::{Consumed, SnapshotId, UdStage};
use serde::{Deserialize, Serialize};

/// The user-data words of an op: `counts[stage]` words per stage (indexed by
/// [`UdStage::index`]), stored back to back from `start` in the output's `user_data`, in
/// [`UdStage::ALL`] order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserDataRef {
    pub start: u32,
    pub counts: [u8; 4],
}

impl UserDataRef {
    pub fn total(&self) -> u32 {
        self.counts.iter().map(|&c| u32::from(c)).sum()
    }

    /// Range of one stage's words inside the output's `user_data`.
    pub fn range(&self, stage: UdStage) -> std::ops::Range<usize> {
        let before: u32 = self.counts[..stage.index()]
            .iter()
            .map(|&c| u32::from(c))
            .sum();
        let s = (self.start + before) as usize;
        s..s + usize::from(self.counts[stage.index()])
    }
}

/// Draw operation and its arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DrawKind {
    /// DRAW_INDEX_AUTO.
    IndexAuto { vertex_count: u32 },
    /// DRAW_INDEX_2: indices at `index_address`.
    Index {
        index_address: u64,
        index_count: u32,
        max_index_count: u32,
    },
    /// DRAW_INDEX_OFFSET_2: indices at the index base + `index_offset`.
    IndexOffset {
        index_offset: u32,
        index_count: u32,
        max_index_count: u32,
    },
    /// DRAW_INDIRECT: arguments at `base + data_offset` (base from SET_BASE, read by the GPU).
    Indirect {
        base: u64,
        data_offset: u32,
        vertex_offset_reg: u16,
        instance_offset_reg: u16,
    },
    /// DRAW_INDEX_INDIRECT: as `Indirect`, indices from the index base (INDEX_BASE /
    /// INDEX_BUFFER_SIZE).
    IndexIndirect {
        base: u64,
        data_offset: u32,
        vertex_offset_reg: u16,
        instance_offset_reg: u16,
        index_offset_reg: Option<u16>,
    },
}

/// A draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrawRecord {
    /// Guest address of the draw packet.
    pub packet: u64,
    pub kind: DrawKind,
    pub initiator: u32,
    pub snapshot: SnapshotId,
    pub user_data: UserDataRef,
    /// Command-processor draw state (not registers): NUM_INSTANCES, INDEX_TYPE, INDEX_BASE,
    /// INDEX_BUFFER_SIZE as of this draw.
    pub instances: u32,
    pub index_type: u32,
    pub index_base: u64,
    pub index_buffer_size: u32,
    /// Bit n: colour slot n enabled by CB_TARGET_MASK.
    pub color_slots: u8,
}

impl DrawRecord {
    pub fn consumed(&self) -> Consumed {
        Consumed {
            dispatch: false,
            color_slots: self.color_slots,
            user_data: self.user_data.counts,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DispatchKind {
    Direct {
        x: u32,
        y: u32,
        z: u32,
    },
    /// Arguments at `base + offset` (base from SET_BASE).
    Indirect {
        base: u64,
        offset: u32,
    },
    /// Arguments at an absolute address (compute-queue form).
    IndirectAddress {
        address: u64,
    },
}

/// A dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DispatchRecord {
    pub packet: u64,
    pub kind: DispatchKind,
    pub initiator: u32,
    pub snapshot: SnapshotId,
    pub user_data: UserDataRef,
}

impl DispatchRecord {
    pub fn consumed(&self) -> Consumed {
        Consumed {
            dispatch: true,
            color_slots: 0,
            user_data: self.user_data.counts,
        }
    }
}

/// What a label write stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DataSource {
    /// No data, only the event (RELEASE_MEM data_sel 0).
    None,
    Imm32(u32),
    Imm64(u64),
    /// The 64-bit GPU clock (data_sel 3). // K4 §7 (timestamp pools)
    GpuClock,
    /// GDS read (data_sel 5): `count` dwords from dword `first` of the GDS (data lo bits 0-15
    /// and 16-31).
    Gds {
        first: u16,
        count: u16,
    },
    /// Another data_sel value.
    Other(u8),
}

/// Why an op is not handled by the fast path (counted per reason; ARCHITECTURE §9).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum UnsupportedReason {
    /// COND_EXEC: the predicate is evaluated by the GPU at execution time.
    CondExec,
    SetPredication,
    /// A packet with the predicate bit set.
    Predicated,
    /// INDIRECT_BUFFER in call mode (its contents are scanned normally).
    IbCall,
    /// The 14-dword branch form (decided on scan-time memory).
    Branch,
    MultiDraw,
    CopyData,
    MemSemaphore,
    GetLodStats,
    Pssr,
    /// An opcode the decoder does not know.
    UnknownOpcode,
    /// A known opcode with an invalid length.
    Malformed,
    /// The stream did not decode.
    DecodeError,
    /// Guest memory (commands or an indirect table) was unreadable.
    MemoryFault,
    /// A register write outside the modelled register files.
    RegisterOutOfRange,
    /// A walk budget was exceeded.
    Budget,
    /// A REWIND inside a called buffer.
    SuspendedInCall,
}

impl UnsupportedReason {
    pub const ALL: [UnsupportedReason; 17] = [
        Self::CondExec,
        Self::SetPredication,
        Self::Predicated,
        Self::IbCall,
        Self::Branch,
        Self::MultiDraw,
        Self::CopyData,
        Self::MemSemaphore,
        Self::GetLodStats,
        Self::Pssr,
        Self::UnknownOpcode,
        Self::Malformed,
        Self::DecodeError,
        Self::MemoryFault,
        Self::RegisterOutOfRange,
        Self::Budget,
        Self::SuspendedInCall,
    ];

    pub fn index(self) -> usize {
        Self::ALL.iter().position(|&r| r == self).unwrap_or(0)
    }
}

/// An operation in stream order. Every variant carries the guest address of its packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Op {
    Draw(DrawRecord),
    Dispatch(DispatchRecord),
    /// RELEASE_MEM: an end-of-pipe (or other) event that writes `data` to `address`.
    LabelWrite {
        packet: u64,
        address: u64,
        data: DataSource,
        event_type: u8,
        gcr_cntl: u16,
        dst_sel: u8,
        int_sel: u8,
    },
    /// The recognised drain: a RELEASE_MEM of `value` immediately followed (only AGC markers in
    /// between) by a WAIT_REG_MEM `== value` on the same address and queue. Becomes an ordering
    /// point in the plan, not a real wait. // K4 S4, E3 §1
    Drain {
        release_packet: u64,
        wait_packet: u64,
        address: u64,
        value: u64,
        is64: bool,
        event_type: u8,
        gcr_cntl: u16,
        /// The release's interrupt selector (INT_SEL: 4 suppresses the write, 1 on a graphics
        /// queue too; 1, 2 and 4 raise the interrupt).
        #[serde(default)]
        int_sel: u8,
    },
    /// Any other WAIT_REG_MEM: `(*address & mask) <function> reference`.
    WaitRegMem {
        packet: u64,
        address: u64,
        reference: u64,
        mask: u64,
        function: u8,
        is64: bool,
        memory: bool,
    },
    EventWrite {
        packet: u64,
        event_type: u8,
        event_index: u8,
        address: Option<u64>,
    },
    AcquireMem {
        packet: u64,
        coher_cntl: u32,
        gcr_cntl: Option<u32>,
        base: u64,
        size: u64,
    },
    PfpSyncMe {
        packet: u64,
    },
    /// WRITE_DATA: `len` dwords from `payload_start` in the output's `payload`.
    WriteData {
        packet: u64,
        dst_sel: u8,
        /// The packet's control dword (DST_SEL bits 8-11, WR_ONE_ADDR bit 16, bit 30, ...).
        #[serde(default)]
        control: u32,
        address: u64,
        payload_start: u32,
        len: u32,
    },
    DmaData {
        packet: u64,
        src_sel: u8,
        dst_sel: u8,
        src: u64,
        dst: u64,
        bytes: u32,
    },
    /// The AGC flip block (present).
    Flip {
        packet: u64,
        handle: u32,
        buffer_index: i32,
        flip_mode: u32,
        flip_arg: u64,
        label: u64,
    },
    /// The AGC wait-until-safe-for-rendering block.
    WaitFlipDone {
        packet: u64,
        buffer_index: i32,
        label: Option<u64>,
    },
    /// An AGC queue reset (register files reset per `op` bits).
    QueueReset {
        packet: u64,
        op: u32,
    },
    /// A context state operation (0 clear, 1 push, 2 pop, 3 push+clear).
    ContextState {
        packet: u64,
        op: u32,
    },
    /// COPY_DATA with every field the command processor needs (no packet re-read later).
    CopyData {
        packet: u64,
        src_sel: u8,
        dst_sel: u8,
        src: u64,
        dst: u64,
        /// The control dword (COUNT_SEL bit 16: 64-bit copy, ...).
        control: u32,
    },
    /// The fast path does not handle this: the raw packet range `[packet, packet + 4*dwords)`
    /// goes to the safe lane.
    Unsupported {
        packet: u64,
        dwords: u32,
        reason: UnsupportedReason,
    },
}

impl Op {
    pub fn packet(&self) -> u64 {
        match *self {
            Op::Draw(d) => d.packet,
            Op::Dispatch(d) => d.packet,
            Op::LabelWrite { packet, .. }
            | Op::WaitRegMem { packet, .. }
            | Op::EventWrite { packet, .. }
            | Op::AcquireMem { packet, .. }
            | Op::PfpSyncMe { packet }
            | Op::WriteData { packet, .. }
            | Op::DmaData { packet, .. }
            | Op::CopyData { packet, .. }
            | Op::Flip { packet, .. }
            | Op::WaitFlipDone { packet, .. }
            | Op::QueueReset { packet, .. }
            | Op::ContextState { packet, .. }
            | Op::Unsupported { packet, .. } => packet,
            Op::Drain { release_packet, .. } => release_packet,
        }
    }

    pub fn is_draw_or_dispatch(&self) -> bool {
        matches!(self, Op::Draw(_) | Op::Dispatch(_))
    }

    pub fn name(&self) -> &'static str {
        match self {
            Op::Draw(_) => "draw",
            Op::Dispatch(_) => "dispatch",
            Op::LabelWrite { .. } => "label-write",
            Op::Drain { .. } => "drain",
            Op::WaitRegMem { .. } => "wait-reg-mem",
            Op::EventWrite { .. } => "event-write",
            Op::AcquireMem { .. } => "acquire-mem",
            Op::PfpSyncMe { .. } => "pfp-sync-me",
            Op::WriteData { .. } => "write-data",
            Op::DmaData { .. } => "dma-data",
            Op::CopyData { .. } => "copy-data",
            Op::Flip { .. } => "flip",
            Op::WaitFlipDone { .. } => "wait-flip-done",
            Op::QueueReset { .. } => "queue-reset",
            Op::ContextState { .. } => "context-state",
            Op::Unsupported { .. } => "unsupported",
        }
    }
}
