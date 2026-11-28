//! A dense index per packet kind (the decoder's stable packet names), for counters.

use psvi_pm4::RegSpace;
use psvi_pm4::decode::{AgcMarker, Packet};

/// Kind names, indexed by [`index`]; equal to `Packet::name()`.
pub const NAMES: [&str; 62] = [
    "FILLER",
    "NOP",
    "NOP(PUSH_MARKER)",
    "NOP(POP_MARKER)",
    "NOP(CONTEXT_STATE)",
    "NOP(PSSR)",
    "NOP(unknown R)",
    "SET_CONTEXT_REG",
    "SET_SH_REG",
    "SET_UCONFIG_REG",
    "SET_UCONFIG_REG_INDEX",
    "SET_CONTEXT_REG_INDIRECT",
    "SET_SH_REG_INDIRECT",
    "SET_UCONFIG_REG_INDIRECT",
    "AGC(WAIT_BEGIN32)",
    "AGC(WAIT_BEGIN64)",
    "AGC(WAIT_END)",
    "AGC(SEM_SIGNAL_BEGIN)",
    "AGC(SEM_WAIT_BEGIN)",
    "AGC(SEM_END)",
    "AGC(DRAW_INDEX_IND_MULTI_BEGIN)",
    "AGC(DRAW_INDEX_MULTI_INST_BEGIN)",
    "AGC(DRAW_INDIRECT_MULTI_BEGIN)",
    "AGC(DRAW_END)",
    "AGC(RESET_QUEUE)",
    "AGC(FLIP)",
    "AGC(WAIT_FLIP_DONE)",
    "SET_BASE",
    "INDEX_BASE",
    "INDEX_BUFFER_SIZE",
    "INDEX_TYPE",
    "NUM_INSTANCES",
    "CLEAR_STATE",
    "DRAW_INDEX_2",
    "DRAW_INDEX_OFFSET_2",
    "DRAW_INDEX_AUTO",
    "DRAW_INDEX_MULTI_INST",
    "DRAW_INDIRECT",
    "DRAW_INDEX_INDIRECT",
    "DRAW_INDIRECT_MULTI",
    "DRAW_INDEX_INDIRECT_MULTI",
    "DISPATCH_DIRECT",
    "DISPATCH_INDIRECT",
    "INDIRECT_BUFFER(chain)",
    "INDIRECT_BUFFER(call)",
    "INDIRECT_BUFFER(branch)",
    "REWIND",
    "COND_EXEC",
    "SET_PREDICATION",
    "RELEASE_MEM",
    "EVENT_WRITE",
    "ACQUIRE_MEM",
    "WAIT_REG_MEM",
    "WAIT_REG_MEM_64",
    "MEM_SEMAPHORE",
    "WRITE_DATA",
    "DMA_DATA",
    "COPY_DATA",
    "PFP_SYNC_ME",
    "GET_LOD_STATS",
    "UNKNOWN",
    "MALFORMED",
];

pub const COUNT: usize = NAMES.len();

/// The kind index of a packet (`NAMES[index(p)] == p.name()`).
#[inline]
pub fn index(p: &Packet<'_>) -> usize {
    match p {
        Packet::Filler => 0,
        Packet::Nop { .. } => 1,
        Packet::PushMarker { .. } => 2,
        Packet::PopMarker { .. } => 3,
        Packet::ContextState { .. } => 4,
        Packet::Pssr { .. } => 5,
        Packet::NopCustom { .. } => 6,
        Packet::SetReg {
            space: RegSpace::Context,
            ..
        } => 7,
        Packet::SetReg {
            space: RegSpace::Sh,
            ..
        } => 8,
        Packet::SetReg {
            space: RegSpace::Uconfig,
            index_form: false,
            ..
        } => 9,
        Packet::SetReg {
            space: RegSpace::Uconfig,
            index_form: true,
            ..
        } => 10,
        Packet::SetRegIndirect {
            space: RegSpace::Context,
            ..
        } => 11,
        Packet::SetRegIndirect {
            space: RegSpace::Sh,
            ..
        } => 12,
        Packet::SetRegIndirect {
            space: RegSpace::Uconfig,
            ..
        } => 13,
        Packet::Agc(m) => match m {
            AgcMarker::WaitBegin32 { .. } => 14,
            AgcMarker::WaitBegin64 { .. } => 15,
            AgcMarker::WaitEnd => 16,
            AgcMarker::SemaphoreSignalBegin { .. } => 17,
            AgcMarker::SemaphoreWaitBegin { .. } => 18,
            AgcMarker::SemaphoreEnd => 19,
            AgcMarker::DrawIndexIndirectMultiBegin => 20,
            AgcMarker::DrawIndexMultiInstBegin => 21,
            AgcMarker::DrawIndirectMultiBegin => 22,
            AgcMarker::DrawEnd => 23,
        },
        Packet::ResetQueue { .. } => 24,
        Packet::Flip { .. } => 25,
        Packet::WaitFlipDone { .. } => 26,
        Packet::SetBase { .. } => 27,
        Packet::IndexBase { .. } => 28,
        Packet::IndexBufferSize { .. } => 29,
        Packet::IndexType { .. } => 30,
        Packet::NumInstances { .. } => 31,
        Packet::ClearState { .. } => 32,
        Packet::DrawIndex2 { .. } => 33,
        Packet::DrawIndexOffset2 { .. } => 34,
        Packet::DrawIndexAuto { .. } => 35,
        Packet::DrawIndexMultiInst { .. } => 36,
        Packet::DrawIndirect { indexed: false, .. } => 37,
        Packet::DrawIndirect { indexed: true, .. } => 38,
        Packet::DrawIndirectMulti { indexed: false, .. } => 39,
        Packet::DrawIndirectMulti { indexed: true, .. } => 40,
        Packet::DispatchDirect { .. } => 41,
        Packet::DispatchIndirect { .. } => 42,
        Packet::IndirectBuffer { chain: true, .. } => 43,
        Packet::IndirectBuffer { chain: false, .. } => 44,
        Packet::Branch { .. } => 45,
        Packet::Rewind { .. } => 46,
        Packet::CondExec { .. } => 47,
        Packet::SetPredication { .. } => 48,
        Packet::ReleaseMem { .. } => 49,
        Packet::EventWrite { .. } => 50,
        Packet::AcquireMem { .. } => 51,
        Packet::WaitRegMem { is64: false, .. } => 52,
        Packet::WaitRegMem { is64: true, .. } => 53,
        Packet::MemSemaphore { .. } => 54,
        Packet::WriteData { .. } => 55,
        Packet::DmaData { .. } => 56,
        Packet::CopyData { .. } => 57,
        Packet::PfpSyncMe => 58,
        Packet::GetLodStats { .. } => 59,
        Packet::Unknown { .. } => 60,
        Packet::Malformed { .. } => 61,
    }
}

/// The index of a kind name.
pub fn by_name(name: &str) -> Option<usize> {
    NAMES.iter().position(|n| *n == name)
}
